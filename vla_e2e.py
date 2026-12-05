import lzma
import pickle
import os
import warnings
import argparse
import cv2

from torchvision import transforms
warnings.filterwarnings('ignore')
os.environ["TOKENIZERS_PARALLELISM"] = "true"
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Union
from contextlib import nullcontext
import copy
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
import wandb
import torch
import random
from models.video_metric import Evaluator
from tqdm import tqdm, trange
from transformers import AutoTokenizer
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from models import Showo, get_mask_chedule
from models.modeling_showo import get_vq_model_class
from models.prompting_utils import UniversalPrompting, create_attention_mask_for_nusc
from models.logging import set_verbosity_info, set_verbosity_error
import torch.nn.functional as F
from training.utils import flatten_omega_conf, mask_or_random_replace_tokens
SYSTEM_PROMPT_LEN = 28


config_path = os.environ.get("E2E_CONFIG_PATH", "configs/e2e_navsim.yaml")
config = OmegaConf.load(config_path)
is_debug = config.experiment.is_debug
if is_debug:
    import debugpy
    try:
        # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
        debugpy.listen(("0.0.0.0", 9501))
        print("Waiting for debugger attach")
        debugpy.wait_for_client()
    except Exception as e:
        pass

try:
    import apex
    is_apex_available = True
except ImportError:
    is_apex_available = False

logger = get_logger(__name__, log_level="INFO")


def batch_forward(batch_size, input, forward, context_length=None, special_token=None, verbose=False):
    if context_length is None and special_token is None:
        return torch.cat([forward(input[i: i + batch_size], ) for i in trange(0, input.shape[0], batch_size, disable=not verbose)], dim=0)
    else:
        return torch.cat(
            [forward(input[i: i + batch_size], context_length=context_length, special_token=special_token ) for i in trange(0, input.shape[0], batch_size, disable=not verbose)],
            dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server_output', type=str)
    args = parser.parse_args()
    config.experiment.server_output = args.server_output
    
    #########################
    # SETUP Accelerator     #
    #########################

    config.worker = OmegaConf.load(config.worker)
    # Enable TF32 on Ampere GPU
    if config.training.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    log_dir = os.path.join(config.experiment.output_dir, "logs")
    accelerator = Accelerator(
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        mixed_precision=config.training.mixed_precision,
        log_with="wandb",
        project_dir=log_dir,
        split_batches=True,
    )
    if accelerator.is_local_main_process:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir,f"{time_str}_train.log") if accelerator.is_local_main_process else None
    
    if accelerator.is_local_main_process:
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            "%m/%d/%Y %H:%M:%S"
        )

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logging.getLogger().addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(formatter)
        logging.getLogger().addHandler(stream_handler)

    if is_debug or config.experiment.eval_only or not config.wandb.enable:
        os.environ["WANDB_MODE"] = "offline"  # debug
    total_batch_size_per_gpu = config.training.batch_size_train_nus #must have context frame tokens
    total_batch_size = config.training.batch_size_train_nus* config.training.gradient_accumulation_steps

    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = total_batch_size_per_gpu

    #####################################
    # SETUP LOGGING, SEED and CONFIG    #
    #####################################
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        set_verbosity_info()
    else:
        set_verbosity_error()

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        resume_wandb_run = config.wandb.resume
        run_id = config.wandb.get("run_id", None)
        if run_id is None:
            resume_wandb_run = False
            run_id = wandb.util.generate_id()
            config.wandb.run_id = run_id

        wandb_init_kwargs = dict(
            name=config.wandb.name,
            id=run_id,
            resume=resume_wandb_run,
            entity=config.wandb.get("entity", None),
            config_exclude_keys=[],
        )
        wandb_config = {k: v for k, v in flatten_omega_conf(config, resolve=True)}
        wandb_config.pop("experiment.eval_from_checkpoint")

        accelerator.init_trackers(
            config.experiment.project,
            config=wandb_config,
            init_kwargs={"wandb": wandb_init_kwargs},
        )

    if accelerator.is_main_process:
        os.makedirs(config.experiment.output_dir, exist_ok=True)
        config_path = Path(config.experiment.output_dir) / "config.yaml"
        logging.info(f"Saving config to {config_path}")
        OmegaConf.save(config, config_path)

    # If passed along, set the training seed now.
    if config.training.seed is not None:
        set_seed(config.training.seed)

    #########################
    # MODELS and OPTIMIZER  #
    #########################
    logger.info("Loading models and optimizer")

    tokenizer = AutoTokenizer.from_pretrained(config.model.showo.llm_model_path, padding_side="left")

    # unified prompting for show-o
    uni_prompting = UniversalPrompting(tokenizer, max_text_len=config.dataset.preprocessing.max_seq_length,
                                       special_tokens=(
                                           "<|soi|>", "<|eoi|>", "<|sod|>", "<|eod|>", "<|t2i|>",
                                           "<|mmu|>", "<|t2d|>", "<|act|>", "<|lvg|>"
                                       ),
                                       ignore_id=-100, cond_dropout_prob=config.training.cond_dropout_prob)

    print('special tokens : \n', uni_prompting.sptids_dict)
    # Initialize model
    if config.model.showo.load_from_showo:
        model = Showo.from_pretrained(config.model.showo.pretrained_model_path).to(accelerator.device)
        if config.model.showo.vocab_size != model.vocab_size:
            model.showo.resize_token_embeddings(config.model.showo.vocab_size)
            model.config.codebook_size = config.model.showo.codebook_size
            model.config.vocab_size = config.model.showo.vocab_size
            model.vocab_size = config.model.showo.vocab_size
            model.output_size = config.model.showo.vocab_size
            model.config.mask_token_id = model.config.vocab_size - 1
            model.mask_token_id = model.config.vocab_size - 1
    else:
        model = Showo(**config.model.showo).to(accelerator.device)
    mask_token_id = model.config.mask_token_id  # 58497

    #embedding expand
    model.init_dataset(config)  # NOTE: after commenting out the line above, init_action is needed
    evaluator = Evaluator(config.model.eval.i3d_path, max_batchsize=config.training.batch_size_val_nus)
    evaluator.eval()
    evaluator.requires_grad_(False)

    # VQ model for processing image into discrete tokens
    vq_model = get_vq_model_class(config.model.vq_model.type)
    if config.model.vq_model.get("pretrained_model_path", None):
        vq_model = vq_model().to(accelerator.device)
        state_dict = torch.load(config.model.vq_model.pretrained_model_path)['model']
        vq_model.load_state_dict(state_dict)
    else:
        vq_model = vq_model.from_pretrained(config.model.vq_model.vq_model_name).to(accelerator.device)
    # ====================================================================================
    vq_model.eval()
    vq_model.requires_grad_(False)

    if config.model.showo.resume_from_pretrain:
        logger.info('load video pretrain from {}'.format(config.model.showo.resume_from_pretrain))
        weights = torch.load(config.model.showo.resume_from_pretrain)
        check_sate = model.load_state_dict(weights, strict=False)

    ####################
    #     Load ckpt    #
    ####################

    path = config.experiment.resume_dir
    if path is not None and path != '':
        accelerator.print(f"resume from checkpoint {path}")
        state_dict = torch.load(f'{path}/unwrapped_model/pytorch_model.bin', map_location="cpu")
        model.load_state_dict(torch.load(f'{path}/unwrapped_model/pytorch_model.bin', map_location="cpu"), strict=False)
        del state_dict

    # Create mask scheduler
    if config.get("mask_schedule", None) is not None:
        schedule = config.mask_schedule.schedule
        args = config.mask_schedule.get("params", {})
        mask_schedule = get_mask_chedule(schedule, **args)
    else:
        mask_schedule = get_mask_chedule(config.training.get("mask_schedule", "cosine"))
    
    
    global_step = 0

    logger.info("Preparing model, optimizer and dataloaders")
    model = accelerator.prepare(model)
    vq_model = vq_model.to(accelerator.device)
    evaluator = evaluator.to(accelerator.device)
    if hasattr(model, 'module'):
        mask_dtype = model.module.showo.model.embed_tokens.weight.dtype
    else:
        mask_dtype = model.showo.model.embed_tokens.weight.dtype

    @torch.no_grad()
    def prepare_inputs_and_labels(
            prev_img: Union[torch.FloatTensor, torch.LongTensor],
            next_img: Union[torch.FloatTensor, torch.LongTensor],
            ego_status: Union[torch.FloatTensor, torch.LongTensor],
            future_trajectories: Union[torch.FloatTensor, torch.LongTensor],
            mode = "navsim",
            is_train: bool = True,
    ):
        B, T, c, h, w = prev_img.shape
        prev_img_tokens = vq_model.get_code(prev_img.reshape(B * T, c, h, w))  # (4, 2, 3, 256, 448) -> (8, 448)
        prev_img_tokens = prev_img_tokens + len(uni_prompting.text_tokenizer)  # len(uni_prompting.text_tokenizer)=50305
        B, T, c, h, w = next_img.shape
        next_img_tokens = vq_model.get_code(next_img.reshape(B * T, c, h, w))
        next_img_tokens = next_img_tokens + len(uni_prompting.text_tokenizer)  # NOTE: this is necessary, to distinguish from text tokens

        if not is_train:
            prev_img_tokens = prev_img_tokens.reshape(B, T, -1)
            next_img_tokens = next_img_tokens.reshape(B, T, -1)
            next_img_mask_tokens = torch.ones_like(next_img_tokens, dtype=next_img_tokens.dtype, device=next_img_tokens.device) * mask_token_id

        # NOTE: this randomly masks a portion
        else:
            next_img_mask_tokens, next_img_tokens, loss_weight, mask_prob = mask_or_random_replace_tokens(
                next_img_tokens,
                mask_token_id,
                config,
                mask_schedule=mask_schedule,
                is_train=is_train,
            )
            prev_img_tokens = prev_img_tokens.reshape(B, T, -1)
            next_img_tokens = next_img_tokens.reshape(B, T, -1)
            next_img_mask_tokens = next_img_mask_tokens.reshape(B, T, -1)

        action_num = future_trajectories.shape[1]
        texts = dict(input_caption=[""]*future_trajectories.shape[0])
        final_input_ids, labels = uni_prompting(
            (texts, prev_img_tokens, next_img_tokens, next_img_mask_tokens, action_num, ego_status),
            mode)
        return final_input_ids, labels

    num_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
    print("Num of Parameters require gradients: {}M".format(num_params / 1e6))

    if config.experiment.eval_only:
        eval_logs = evaluate(model,
                             vq_model,
                             config,
                             mask_dtype,
                             accelerator,
                             global_step,
                             uni_prompting,
                             prepare_inputs_and_labels)
        return eval_logs

def parse_raw(raw_data):
    nusc_cameras = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
    obs, info = raw_data
    raw_imgs = {}
    
    for cam in nusc_cameras:
        im = obs['rgb'][cam]
        raw_imgs[cam] = im

    prev_img = obs['rgb']['CAM_FRONT']  # (450, 800, 3), uint8
    prev_img = Image.fromarray(prev_img)  # convert to a PIL Image object for easier downstream processing
    transform = transforms.Compose([
        transforms.Resize((256, 448),
        interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((256, 448)),
        transforms.ToTensor(),  
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                            std=[0.5, 0.5, 0.5])
    ])

    prev_img = transform(prev_img)  # (3, 256, 448), float32

    velo, acc = np.zeros(2), np.zeros(2)
    command = np.zeros(4)
    if info['command'] == 0:  # right turn
        command[2] = 1
    elif info['command'] == 1:  # left turn
        command[0] = 1
    elif info['command'] == 2:  # go straight
        command[1] = 1
    # command[1] = 1  # NOTE: this command needs to be tested later
    OPENCV2IMU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    ego_pose = OPENCV2IMU @ info['ego_pos']
    # yaw = -info['ego_rot'][1]  # NOTE: this yaw needs to be tested later
    yaw = -info['ego_steer']
    forward_velo = info['ego_velo']
    forward_acc = info['accelerate']
    velo[0] = forward_velo * np.cos(yaw)
    velo[1] = forward_velo * np.sin(yaw)
    acc[0] = forward_acc * np.cos(yaw)
    acc[1] = forward_acc * np.sin(yaw)
    ego_status = np.concatenate([velo, acc, command], axis=0)  # (8,)
    
    data = {
        'prev_img': prev_img,
        'ego_status': ego_status,
        'raw_imgs': raw_imgs,
    }

    return data

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def save_frame(raw_image, traj_poses, cam_params, save_fn):
    nusc_cameras = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT']
    plan_traj = np.stack([
        traj_poses[:, 0],
        1.4*np.ones_like(traj_poses[:, 1]),
        traj_poses[:, 1],
    ], axis=1)
    
    intrinsic_dict = cam_params['CAM_FRONT']['intrinsic']
    intrinsic = np.eye(4)
    fx = fov2focal(intrinsic_dict['fovx'], intrinsic_dict['W'])
    fy = fov2focal(intrinsic_dict['fovy'], intrinsic_dict['H'])
    intrinsic[0, 0], intrinsic[1, 1] = fx, fy
    intrinsic[0, 2], intrinsic[1, 2] = intrinsic_dict['cx'], intrinsic_dict['cy']
    uvz_traj = (intrinsic[:3, :3] @ plan_traj.T).T
    uv_traj = uvz_traj[:, :2] / uvz_traj[:, 2][:, None]
    uv_traj_int = uv_traj.astype(int)
    
    images = []
    for cam in nusc_cameras:
        im = raw_image[cam]
        if cam == 'CAM_FRONT':
            for point in uv_traj_int:
                im = cv2.circle(im, point, radius=5, color=(192, 152, 7), thickness=-1)
        images.append(im)
    images = cv2.cvtColor(cv2.hconcat(images), cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_fn+'.jpg', images)

@torch.no_grad
def evaluate(model,
             vq_model,
             config,
             mask_dtype,
             accelerator,
             global_step,
             uni_prompting,
             prepare_inputs_and_labels):

    os.makedirs(config.experiment.server_output, exist_ok=True)
    obs_pipe = os.path.join(config.experiment.server_output, 'obs_pipe')
    plan_pipe = os.path.join(config.experiment.server_output, 'plan_pipe')
    if not os.path.exists(obs_pipe):
        os.mkfifo(obs_pipe)
    if not os.path.exists(plan_pipe):
        os.mkfifo(plan_pipe)
    print('Ready for recieving')

    model.eval()

    logger.info("validation PDMS...")
    os.makedirs(config.experiment.output_dir, exist_ok=True)
    os.makedirs(f'{config.experiment.output_dir}/traj', exist_ok=True)
    prev_prev_img = None
    cnt = 0
    output_folder = os.path.join(config.experiment.server_output, 'vla')
    os.makedirs(output_folder, exist_ok=True)
    with torch.no_grad():
        while True:
            with open(obs_pipe, "rb") as pipe:
                raw_data = pipe.read()
                raw_data = pickle.loads(raw_data)
            print('received')
            
            if raw_data == 'Done':
                exit(0)
            
            data = parse_raw(raw_data)
            if prev_prev_img is None:
                prev_img = torch.cat([data['prev_img'].unsqueeze(0), data['prev_img'].unsqueeze(0)], dim=0).unsqueeze(0)  # (1, 2, 3, 256, 448)
                prev_prev_img = data['prev_img'].unsqueeze(0)  # (1, 3, 256, 448)
            else:
                prev_img = torch.cat([copy.deepcopy(prev_prev_img), data['prev_img'].unsqueeze(0)], dim=0).unsqueeze(0)  # (1, 2, 3, 256, 448)
                prev_prev_img = data['prev_img'].unsqueeze(0)
            next_img = copy.deepcopy(prev_img)
            ego_status = torch.from_numpy(data['ego_status']).unsqueeze(0).float()  # (1, 8)
            print('ego_status', ego_status)

            batch_size = 1
            (prev_img, next_img, ego_status) = (
                prev_img.to(accelerator.device, non_blocking=True),
                next_img.to(accelerator.device, non_blocking=True),
                ego_status.to(accelerator.device, non_blocking=True) if config.experiment.add_ego else None,
            )
            future_trajectories = torch.zeros((1, 8, 3), device=accelerator.device, dtype=torch.float64)
            
            time_0 = time.time()
            with (torch.no_grad()):
                # Encode images to image tokens, mask them and create input and labels
                B, Tp, Tn = prev_img.shape[0], prev_img.shape[1], next_img.shape[1]  # T is the length of dynamic frames
                input_ids, labels = prepare_inputs_and_labels(prev_img = prev_img,
                                                            next_img = next_img,
                                                            ego_status=ego_status,
                                                            future_trajectories=future_trajectories,
                                                            mode='my_navsim_'+config.experiment.stage,
                                                            is_train=False) # (1, 1890)

                attention_mask = create_attention_mask_for_nusc(input_ids, # (B,1,L,L)
                                                                pad_id=int(uni_prompting.sptids_dict['<|pad|>']),
                                                                soi_id=int(uni_prompting.sptids_dict['<|soi|>']),
                                                                eoi_id=int(uni_prompting.sptids_dict['<|eoi|>']),
                                                                rm_pad_in_image=True,
                                                                return_inverse_mask=True,
                                                                mask_future_ratio=None)

                attention_mask = attention_mask.to(mask_dtype)

            soi_input_idx = torch.where(input_ids == uni_prompting.sptids_dict['<|soi|>'].to(input_ids.device))[1].unique()
            mmu_index = torch.where(input_ids == uni_prompting.sptids_dict['<|sot|>'].to(input_ids.device))[1].unique()
            action_len = future_trajectories.shape[1]
            #add cmd token
            input_embed = model.showo.model.embed_tokens(input_ids[:, :soi_input_idx[Tp]])  # (8, 972, 2048)
            if ego_status is not None:
                ego_token = model.ego_forward(ego_status.to(input_embed.dtype))
                input_embed[:, mmu_index[0]-1-action_len-1, :] = ego_token  # NOTE: there is an act token before this
            input_attention_mask = attention_mask[:, :, :soi_input_idx[Tp], :soi_input_idx[Tp]]
            try:
                with torch.autocast("cuda", dtype=torch.float32, enabled=accelerator.mixed_precision != "no"):
                    gen_image_token_ids, traj, _, _, _, _ = accelerator.unwrap_model(model).navsim_gen(input_embed=input_embed,
                                                attention_mask=input_attention_mask,
                                                config=config,
                                                action_len=action_len,
                                                uni_prompting=uni_prompting,
                                                ego_status=ego_status,
                                                Tp=Tp,
                                                input_ids=input_ids,
                                                stage=config.experiment.stage,
                                                predefine_std=False  # NOTE: currently only mu is used for evaluation, no random sampling, so std is not needed
                                                )
            except Exception as e:
                traj = None

            if traj is not None:  # (1, 8, 3)
                way_points = traj[0, :, :2].cpu().numpy()[:, ::-1]  # (t, 2)   # NOTE: x and y need to be swapped here, because in navsim x is forward/backward and y is left/right, while in our model x is left/right and y is forward/backward
                cam_params = raw_data[1]['cam_params']
                save_fn = os.path.join(output_folder, f'{str(cnt).zfill(4)}')
                save_frame(data['raw_imgs'], way_points, cam_params, save_fn)
                with open(plan_pipe, "wb") as pipe:
                    pipe.write(pickle.dumps(way_points))
                print('sent')
                #####################################
                # ---------video metrics------------#
                #####################################
                infer_time = time.time() - time_0
                logger.info(f'infer_time:{infer_time} seconds')
                # ======================================================================================================================
                gen_image_token_ids = gen_image_token_ids.reshape(-1, 16, 28)
                gen_image_token_ids = F.pad(
                                gen_image_token_ids,
                                pad=(0, 32-28, 0, 32-16),   # pad 4 on the right, 16 on the bottom
                                mode="replicate",  # replicate   constant
                                value=0
                            )
                gen_image_token_ids = gen_image_token_ids.reshape(-1, 1024)
                predicted_images = vq_model.decode_code(gen_image_token_ids)
                predicted_images = torch.clamp((predicted_images + 1.0) / 2.0, min=0.0, max=1.0)
                
                # =============== save to disk ======================
                images = predicted_images * 255.0
                images = images[:, :, :256, :448]
                images = images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
                pil_images = [Image.fromarray(image) for image in images]
                save_dir = f"{config.experiment.output_dir}/pred_img/step_{global_step}/batch_0"
                os.makedirs(save_dir, exist_ok=True)
                for im, img in enumerate(pil_images):
                    im_idx = im // 2
                    img.save(os.path.join(save_dir, f"image_{im_idx}_rgb_pred.png" if im % 2 == 0 else f"image_{im_idx}_dep_pred.png"))
                # gt future
                gt_next_img = torch.clamp((next_img + 1.0) / 2.0, min=0.0, max=1.0) * 255.0
                gt_next_img = gt_next_img.permute(0, 1, 3, 4, 2).cpu().numpy().astype(np.uint8)
                for im_idx in range(batch_size):
                    cur_next_img = Image.fromarray(gt_next_img[im_idx][0])
                    cur_next_img.save(os.path.join(save_dir, f"image_{im_idx}_rgb_gt.png"))
                    cur_next_img = Image.fromarray(gt_next_img[im_idx][1])
                    cur_next_img.save(os.path.join(save_dir, f"image_{im_idx}_dep_gt.png"))
                # current frame
                gt_prev_img = torch.clamp((prev_img + 1.0) / 2.0, min=0.0, max=1.0) * 255.0
                gt_prev_img = gt_prev_img.permute(0, 1, 3, 4, 2).cpu().numpy().astype(np.uint8)
                for im_idx in range(batch_size):
                    cur_next_img = Image.fromarray(gt_prev_img[im_idx][1])
                    cur_next_img.save(os.path.join(save_dir, f"image_{im_idx}_cur.png"))

                # range is 0-1, shape is (bs, t, 3, h, w)
                pixel_values = torch.clamp((next_img + 1.0) / 2.0, min=0.0, max=1.0)  
                pixel_values = pixel_values.repeat(1, 5, 1, 1, 1)
                predicted_images = predicted_images[:, :, :256, :448]
                predicted_images = predicted_images.reshape(B, Tp, 3, 256, 448)
                predicted_images = predicted_images.repeat(1, 5, 1, 1, 1)
                # ======================================================================================================================
            else:
                with open(plan_pipe, "wb") as pipe:
                    pipe.write(pickle.dumps(None))
                print('Waiting for visualize tasks...')
                exit(0)
            
            cnt += 1



    if accelerator.num_processes > 1:
        accelerator.wait_for_everyone()

    logger.info("validation finished...")
    if accelerator.is_main_process:
        return None
    else:
        return None


if __name__ == "__main__":

    main()
