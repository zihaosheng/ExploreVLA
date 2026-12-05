# coding=utf-8
# Copyright 2024 NUS Show Lab, HuggingFace.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn.functional as F
from transformers import AutoConfig
from .modeling_utils import ConfigMixin, ModelMixin, register_to_config
from .phi import PhiForCausalLM
from models.compressive_vq_model import Compressive_magvit_v2, MAGVITv2
from models.prompting_utils import create_attention_mask_for_nusc

def get_vq_model_class(model_type):
    if model_type == "magvitv2":
        return MAGVITv2
    elif model_type == "Compressive_magvit_v2":
        return Compressive_magvit_v2
    else:
        raise ValueError(f"model_type {model_type} not supported.")

class Showo(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
            self,
            w_clip_vit,
            vocab_size,
            llm_vocab_size,
            llm_model_path='',
            codebook_size=8192,
            num_vq_tokens=256,
            load_from_showo=True,
            **kwargs,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.register_to_config(mask_token_id=vocab_size - 1)
        if load_from_showo:
            config = AutoConfig.from_pretrained(llm_model_path)#llm
            self.showo = PhiForCausalLM(config)
        else:
            self.showo = PhiForCausalLM.from_pretrained(llm_model_path, attn_implementation='sdpa')
        self.showo.resize_token_embeddings(self.vocab_size)
        self.output_size = self.vocab_size

        if self.w_clip_vit:
            self.mm_projector = torch.nn.Sequential(
                torch.nn.Linear(1024, 2048),
                torch.nn.GELU(),
                torch.nn.Linear(2048, 2048)
            )

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = True
    
    def init_action(self, sequence_length, out_dim):
        # Action query token
        hidden_size = self.showo.config.hidden_size
        self.action_queries = torch.nn.Embedding(sequence_length, hidden_size)
        self.action_queries.weight.data.fill_(0)
        # Action prediction
        self.pred_act_mlps = torch.nn.ModuleList([
            torch.nn.Linear(hidden_size, hidden_size//2),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_size//2, hidden_size//2)])
        self.pred_trajectory = torch.nn.Linear(hidden_size // 2, out_dim)
        self.pred_traj_log_std = torch.nn.Linear(hidden_size // 2, out_dim)
        self.tj_criterion = torch.nn.L1Loss()  # use L1 Loss

    def init_ego_pretrain(self, sequence_length=2):
        hidden_size = self.showo.config.hidden_size
        self.ego_mlps_pretrain = torch.nn.ModuleList([
            torch.nn.Linear(sequence_length, hidden_size//2),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_size//2, hidden_size)])
    
    def init_ego(self, sequence_length=13):
        hidden_size = self.showo.config.hidden_size
        self.ego_mlps = torch.nn.ModuleList([
            torch.nn.Linear(sequence_length, hidden_size//2),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_size//2, hidden_size)])
    
    def init_cmd(self, sequence_length=3):
        hidden_size = self.showo.config.hidden_size
        self.cmd_queries = torch.nn.Embedding(sequence_length, hidden_size)


    def action_forward(self, x, sample=True, predefine_std=True):
        for layer in self.pred_act_mlps:
            x = layer(x)
        mu = self.pred_trajectory(x)
        if predefine_std:
            std_ = [
                    [0.06463987, 0.01758766, 0.00709365],
                    [0.11992606, 0.02745993, 0.00918733],
                    [0.19475639, 0.04567073, 0.01228765],
                    [0.28922957, 0.07249039, 0.01631411],
                    [0.41779786, 0.11050427, 0.02160884],
                    [0.58962940, 0.16221277, 0.02816031],
                    [0.83235120, 0.23558149, 0.03752577],
                    [1.18337150, 0.33442630, 0.05021182],
                ]
            std = torch.tensor(std_, device=mu.device, dtype=mu.dtype).unsqueeze(0).repeat(mu.shape[0], 1, 1)
            log_std = torch.log(std)
        else:
            log_std = torch.clamp(self.pred_traj_log_std(x), -5, 2)
            std = torch.exp(log_std)

        dist = torch.distributions.Normal(mu, std)

        if sample:
            a = dist.rsample()
        else:
            a = mu
        log_prob = dist.log_prob(a)

        return {
            "pred": a,
            "log_prob": log_prob,
            "mu": mu,
            "log_std": log_std,
            "dist": dist
        }
    
    def ego_pretrain_forward(self, x):
        for layer in self.ego_mlps_pretrain:
            x = layer(x)  #used as ego input
        return x
    
    def ego_forward(self, x):
        for layer in self.ego_mlps:
            x = layer(x)  #used as ego input
        return x

    def init_dataset(self, config):
        if config.dataset.dataset_use == 'sft_nuscenes':
            self.init_action(sequence_length=6, out_dim=2)
            if config.experiment.add_ego:
                print(f"adding ego status for {config.dataset.dataset_use}")
                self.init_ego(sequence_length=13)
            if config.experiment.add_cmd:
                print(f"adding high level command for {config.dataset.dataset_use}")
                self.init_cmd()
        elif config.dataset.dataset_use == 'sft_navsim':
            self.init_action(sequence_length=8, out_dim=3)
            if config.experiment.add_ego:
                print(f"adding ego status and cmd for {config.dataset.dataset_use}")
                self.init_ego(sequence_length=8)
        else:
            pass
        if config.dataset.dataset_use == 'sft_nuscenes':
            self.init_ego_pretrain(sequence_length=2)
        elif config.dataset.dataset_use == 'sft_navsim':
            self.init_ego_pretrain(sequence_length=3)

    def forward(
            self,
            input_ids,
            input_embeddings=None,
            attention_mask=None,
            labels=None,
            spcial_dict=None,
            label_smoothing=0.0,
            batch_size_t2d=1,
            batch_size_d2t=1,
            batch_size_lm=1,
            batch_size_mmu=1,
            max_seq_length=128,
            labels_mask_text=None,
            labels_mask_image=None,
            Img_idx=None,
            action_idx=None,
            text_idx=None,
            tokenizer_len=None,
            past_key_values=None,

            **kwargs,
    ):

        if labels is None:
            infer_output = self.showo(input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=True)
            logits = infer_output["logits"]
            past_keys_values = infer_output["past_key_values"]

            return logits, past_keys_values
        else:
            if input_embeddings is None:
                logits = self.showo(input_ids=input_ids, attention_mask=attention_mask)['logits']
            else:
                logits = self.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask)['logits']#(8,L,C)


            input_d2t, input_lm, input_mmu = torch.split(input_ids, [batch_size_d2t, batch_size_lm, batch_size_mmu], dim=0)
            logits_d2t, logits_lm, logits_mmu = torch.split(logits, [batch_size_d2t, batch_size_lm, batch_size_mmu], dim=0)
            labels_d2t, labels_lm, labels_mmu = torch.split(labels, [batch_size_d2t, batch_size_lm, batch_size_mmu], dim=0)

            #d2t
            sod_d2t = torch.where(input_d2t[0]==spcial_dict['<|sod|>'].to(input_d2t.device))[-1]
            eod_d2t = torch.where(input_d2t[0] == spcial_dict['<|eod|>'].to(input_d2t.device))[-1]
            soi_d2t = torch.where(input_d2t[0] == spcial_dict['<|soi|>'].to(input_d2t.device))[-1]
            eoi_d2t = torch.where(input_d2t[0] == spcial_dict['<|eoi|>'].to(input_d2t.device))[-1]

            loss_d2t_prev = F.cross_entropy(
                logits_d2t[:,eoi_d2t[0]+1:soi_d2t[1]].contiguous().view(-1, self.output_size), #
                labels_d2t[:,eoi_d2t[0]+1:soi_d2t[1]].contiguous().view(-1), ignore_index=-100, reduce=False,#
            )
            amplify_weight = labels_d2t[:,eoi_d2t[0]+1:soi_d2t[1]].contiguous() == input_d2t[:,eoi_d2t[0]+1:soi_d2t[1]].contiguous()
            amplify_weight = amplify_weight.contiguous().view(-1)
            weights_dynamic = amplify_weight * 0.4 + (~amplify_weight) * 1
            loss_d2t_prev = sum(loss_d2t_prev * weights_dynamic.to(loss_d2t_prev.dtype)) / len(loss_d2t_prev)



            loss_d2t_next = F.cross_entropy(
                logits_d2t[:,eoi_d2t[1]+1:eod_d2t[-1]+1].contiguous().view(-1, self.output_size), #
                labels_d2t[:,eoi_d2t[1]+1:eod_d2t[-1]+1].contiguous().view(-1), ignore_index=-100,reduce=False, #
            )
            amplify_weight = labels_d2t[:,eoi_d2t[1]+1:eod_d2t[-1]+1].contiguous() == input_d2t[:,eoi_d2t[1]+1:eod_d2t[-1]+1].contiguous()
            amplify_weight = amplify_weight.contiguous().view(-1)
            weights_dynamic = amplify_weight * 0.4 + (~amplify_weight) * 1
            loss_d2t_next = sum(loss_d2t_next * weights_dynamic.to(loss_d2t_next.dtype)) / len(loss_d2t_next)


            loss_d2t_text = F.cross_entropy(
                    logits_d2t[:, eod_d2t[-1]+1:-1].contiguous().view(-1, self.output_size),
                    labels_d2t[:, eod_d2t[-1]+1+1:].contiguous().view(-1), ignore_index=-100,
            )
            loss_d2t = loss_d2t_prev+loss_d2t_next+loss_d2t_text

            #lm
            loss_lm = F.cross_entropy(
                    logits_lm[:, :-1].contiguous().view(-1, self.output_size),
                    labels_lm[:, 1:].contiguous().view(-1), ignore_index=-100,
            )
            #mmu
            loss_mmu = F.cross_entropy(
                    logits_mmu[:, :-1].contiguous().view(-1, self.output_size),
                    labels_mmu[:, 1:].contiguous().view(-1), ignore_index=-100,
            )
            return logits, loss_d2t, loss_lm, loss_mmu, input_d2t, logits_d2t

        return logits
    
    def nus_forward(
        self,
        inputs,
        attention_mask = None,
        labels = None,
        batch_size = None,
        action_len = None,
        sptids_dict= None,
        past_key_values = None,
        gt_tj = None,
        gen_type = None,
        motion_weight=False,
        ego_status=None,
        H_cmd=None,
        mode='nusc',
        plan_mask=None,
        nfp_coffe = None,
        stage='pretrain',  # 'sft'
        ** kwargs,
    ):
        if labels is None:#infer
            if gen_type in ['frame']:
                if len(inputs.shape) == 3:
                    infer_output = self.showo(inputs_embeds=inputs, attention_mask=attention_mask)
                else:
                    infer_output = self.showo(input_ids=inputs, attention_mask=attention_mask)
                return infer_output["logits"]
            elif gen_type not in ['trj','embed']:
                infer_output = self.showo(input_ids=inputs, attention_mask=attention_mask, past_key_values=past_key_values,
                                          use_cache=True, output_hidden_states=True)
            else:
                infer_output = self.showo(inputs_embeds=inputs, attention_mask=attention_mask, past_key_values=past_key_values,
                                          use_cache=True, output_hidden_states=True)
            logits = infer_output["logits"]
            past_keys_values = infer_output["past_key_values"]
            hidden_states = infer_output['hidden_states'][-1]
            return logits, past_keys_values, hidden_states

        else:#train
            input_embeddings = self.showo.model.embed_tokens(inputs)  # (4, 1896) --> (4, 1896, 2048)
            mmu_index = torch.where(inputs == sptids_dict['<|sot|>'].to(inputs.device))[1].unique()
            eoi_img = torch.where(inputs == sptids_dict['<|eoi|>'].to(inputs.device))[1].unique()  # NOTE: in response to the above, this is fine because the text length is the same, likely because the batch was padded
            # act_index = torch.where(inputs == sptids_dict['<|act|>'].to(inputs.device))[1].unique() # not usable, because cmd, ego, and act all use this as a placeholder

            #add status or cmd token embeddings
            pad_info = 0
            # NOTE: this index is closely tied to `my_nusc_prompt_front`
            if ego_status is not None:
                ego_token = self.ego_forward(ego_status.to(input_embeddings.dtype))
                input_embeddings[:, mmu_index[0]-1-action_len-1, :] = ego_token  # NOTE: there is an act token before this
                pad_info = 1
            if H_cmd is not None:
                cmd_queries = self.cmd_queries(H_cmd).to(input_embeddings.dtype)  # (4, 2048)
                input_embeddings[:, mmu_index[0]-1-action_len-pad_info-1, :] = cmd_queries  # NOTE: there is an act token before this
            
            assert len(mmu_index) == 2, f"Expected 2 unique values in sot_index, but got {mmu_index}"

            if stage=='pretrain':
                # replace action queries
                gt_tj = gt_tj.to(input_embeddings.dtype)
                gt_features = self.ego_pretrain_forward(gt_tj)  # (4, 6, 2048)
                input_embeddings[:, mmu_index[0]-action_len:mmu_index[0], :] = gt_features

                if input_embeddings is None:
                    outputs = self.showo(input_ids=inputs, attention_mask=attention_mask, output_hidden_states=True)
                else:
                    outputs = self.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask, output_hidden_states=True)  # (8,L,C)

                logits, hidden_states = outputs['logits'], outputs['hidden_states'][-1]
                # 1. qa loss
                loss_qa = F.cross_entropy(
                    logits[:, mmu_index[0]:mmu_index[1]-1].contiguous().view(-1, self.output_size),
                    labels[:, mmu_index[0]+1:mmu_index[1]].contiguous().view(-1), ignore_index=-100,
                )
                # 2. video loss
                if mode == 'nusc':
                    if motion_weight == True:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                            reduce=False,
                        )

                        amplify_weight = labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous() == inputs[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous()
                        amplify_weight = amplify_weight.view(-1)
                        weights_dynamic = amplify_weight * nfp_coffe.beta_coffe + (~amplify_weight) * nfp_coffe.alpha_coffe #amplify_weight * 0.4 + (~amplify_weight) * 1
                        loss_dynamic = sum(loss_dynamic * weights_dynamic.to(loss_dynamic.dtype)) / len(loss_dynamic)
                    else:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                        )
                    return logits, loss_qa, loss_dynamic, mmu_index, eoi_img
            elif stage == 'sft':
                # replace action queries
                act_queries = self.action_queries(torch.arange(action_len)[None, ...].repeat(batch_size, 1).to(inputs.device))
                act_queries = act_queries.to(input_embeddings.dtype)
                gt_tj = gt_tj.to(input_embeddings.dtype)
                #add status or cmd token embeddings

                input_embeddings[:, mmu_index[0]-action_len:mmu_index[0], :] = act_queries  # NOTE: there is an act token before this

                if input_embeddings is None:
                    outputs = self.showo(input_ids=inputs, attention_mask=attention_mask, output_hidden_states=True)
                else:
                    outputs = self.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask, output_hidden_states=True)  # (8,L,C)

                logits, hidden_states = outputs['logits'], outputs['hidden_states'][-1]
                # 1. qa loss
                loss_qa = F.cross_entropy(
                    logits[:, mmu_index[0]:mmu_index[1]-1].contiguous().view(-1, self.output_size),
                    labels[:, mmu_index[0]+1:mmu_index[1]].contiguous().view(-1), ignore_index=-100,
                )
                # 2. video loss
                if mode == 'nusc':
                    if motion_weight == True:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                            reduce=False,
                        )

                        amplify_weight = labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous() == inputs[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous()
                        amplify_weight = amplify_weight.view(-1)
                        weights_dynamic = amplify_weight * nfp_coffe.beta_coffe + (~amplify_weight) * nfp_coffe.alpha_coffe #amplify_weight * 0.4 + (~amplify_weight) * 1
                        loss_dynamic = sum(loss_dynamic * weights_dynamic.to(loss_dynamic.dtype)) / len(loss_dynamic)
                    else:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                        )
                    # 3. act loss
                    traj_output = self.action_forward(hidden_states[:, mmu_index[0]-action_len:mmu_index[0]])
                    if plan_mask is not None:
                        plan_mask=plan_mask.to(device=logits_tj.device, dtype=logits_tj.dtype)
                        loss_tj = -(traj_output["dist"].log_prob(gt_tj) * plan_mask).mean()
                    else:
                        loss_tj = -traj_output["dist"].log_prob(gt_tj).mean()
                    return logits, loss_qa, loss_dynamic, loss_tj, mmu_index, eoi_img
                else:
                    # 3. act loss
                    logits_tj = self.action_forward(hidden_states[:, mmu_index[0]-action_len:mmu_index[0]])
                    loss_tj = self.tj_criterion(logits_tj, gt_tj)

                    return logits, loss_qa, loss_tj, mmu_index, eoi_img

        return logits

    def navsim_forward(
        self,
        inputs,
        attention_mask = None,
        labels = None,
        batch_size = None,
        action_len = None,
        sptids_dict= None,
        past_key_values = None,
        gt_tj = None,
        gen_type = None,
        motion_weight=False,
        ego_status=None,
        mode='navsim',
        frame_bias = 4.0,
        nfp_coffe=None,
        stage='pretrain',  # 'sft'
        ** kwargs,
    ):
        if labels is None:#infer
            if gen_type in ['frame']:
                if len(inputs.shape) == 3:
                    infer_output = self.showo(inputs_embeds=inputs, attention_mask=attention_mask)
                else:
                    infer_output = self.showo(input_ids=inputs, attention_mask=attention_mask)
                return infer_output["logits"]
            elif gen_type not in ['trj','embed']:
                infer_output = self.showo(input_ids=inputs, attention_mask=attention_mask, past_key_values=past_key_values,
                                          use_cache=True, output_hidden_states=True)
            else:
                infer_output = self.showo(inputs_embeds=inputs, attention_mask=attention_mask, past_key_values=past_key_values,
                                          use_cache=True, output_hidden_states=True)
            logits = infer_output["logits"]
            past_keys_values = infer_output["past_key_values"]
            hidden_states = infer_output['hidden_states'][-1]
            return logits, past_keys_values, hidden_states
        
        else:#train
            input_embeddings = self.showo.model.embed_tokens(inputs)
            mmu_index = torch.where(inputs == sptids_dict['<|sot|>'].to(inputs.device))[1].unique()  # [940, 974]
            eoi_img = torch.where(inputs == sptids_dict['<|eoi|>'].to(inputs.device))[1].unique()

            ego_token = self.ego_forward(ego_status.to(input_embeddings.dtype))  # (bs, 8) -> (bs, 2048)
            input_embeddings[:, mmu_index[0]-1-action_len-1, :] = ego_token  # NOTE: there is an act token before this
            
            assert len(mmu_index) == 2, f"Expected 2 unique values in sot_index, but got {mmu_index}"

            if stage=='pretrain':
                # NOTE: pass gt trajectory through a linear layer to become (4, 6, 2048)
                gt_tj = gt_tj.to(input_embeddings.dtype)  # (bs, 8, 3)
                gt_features = self.ego_pretrain_forward(gt_tj)  # (bs, 8, 2048)
                input_embeddings[:, mmu_index[0]-action_len:mmu_index[0], :] = gt_features

                if input_embeddings is None:
                    outputs = self.showo(input_ids=inputs, attention_mask=attention_mask, output_hidden_states=True)
                else:
                    outputs = self.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask, output_hidden_states=True)  # (8,L,C)

                logits, hidden_states = outputs['logits'], outputs['hidden_states'][-1]
                # 1. qa loss
                # 2. video loss
                if mode == 'navsim':
                    if motion_weight == True:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                            reduce=False,
                        )

                        amplify_weight = labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous() == inputs[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous()
                        amplify_weight = amplify_weight.view(-1)
                        weights_dynamic = amplify_weight * nfp_coffe.beta_coffe + (~amplify_weight) * nfp_coffe.alpha_coffe #amplify_weight * 0.4 + (~amplify_weight) * 1
                        loss_dynamic = sum(loss_dynamic * weights_dynamic.to(loss_dynamic.dtype)) / len(loss_dynamic)
                    else:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                        )
                    return logits, loss_dynamic, mmu_index, eoi_img

            elif stage == 'sft':
                # replace action queries
                act_queries = self.action_queries(torch.arange(action_len)[None, ...].repeat(batch_size, 1).to(inputs.device))
                act_queries = act_queries.to(input_embeddings.dtype)
                gt_tj = gt_tj.to(input_embeddings.dtype)
                #add status or cmd token embeddings

                input_embeddings[:, mmu_index[0]-action_len:mmu_index[0], :] = act_queries  # NOTE: there is an act token before this

                if input_embeddings is None:
                    outputs = self.showo(input_ids=inputs, attention_mask=attention_mask, output_hidden_states=True)
                else:
                    outputs = self.showo(inputs_embeds=input_embeddings, attention_mask=attention_mask, output_hidden_states=True)  # (8,L,C)

                logits, hidden_states = outputs['logits'], outputs['hidden_states'][-1]
                # 1. qa loss
                # 2. video loss
                if mode == 'navsim':
                    if motion_weight == True:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                            reduce=False,
                        )

                        amplify_weight = labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous() == inputs[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous()
                        amplify_weight = amplify_weight.view(-1)
                        weights_dynamic = amplify_weight * nfp_coffe.beta_coffe + (~amplify_weight) * nfp_coffe.alpha_coffe #amplify_weight * 0.4 + (~amplify_weight) * 1
                        loss_dynamic = sum(loss_dynamic * weights_dynamic.to(loss_dynamic.dtype)) / len(loss_dynamic)
                    else:
                        loss_dynamic = F.cross_entropy(
                            logits[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1, self.output_size),  #
                            labels[:, mmu_index[-1]+1:eoi_img[-1]+1].contiguous().view(-1), ignore_index=-100,  #
                        )
                    # 3. act loss
                    traj_output = self.action_forward(hidden_states[:, mmu_index[0]-action_len:mmu_index[0]])
                    loss_tj = -traj_output["dist"].log_prob(gt_tj).mean()

                    return logits, loss_dynamic, loss_tj, mmu_index, eoi_img
                else:
                    # 3. act loss
                    logits_tj = self.action_forward(hidden_states[:, -8:])
                    loss_tj = self.tj_criterion(logits_tj, gt_tj)

                    return logits, loss_tj, mmu_index, eoi_img

        return logits
   
    def nusc_gen(
        self,
        input_embed: torch.LongTensor = None,
        uncond_input_ids: torch.LongTensor = None,
        attention_mask=None,
        config=None,
        gen_frames=11, #11
        sod_ids=None,
        labels=None,
        action_len=6,
        uni_prompting=None,
        gt_tj=None,  # only training (x,y)
        max_token=3000,
        max_text_token=30,#30, #200,
        stage="pretrain",
        Tp=2,
        input_ids=None,
        ** kwargs,
    ):
        B = input_embed.shape[0]
        
        cur_input = input_embed
        gentext_token = []
        genframe_token = []
        pred_trj = []
        text_trj_length = 1
        total_length = cur_input.shape[1]
        input_len = cur_input.shape[1]
        mask_device = attention_mask.device
        frame_num = 450
        attention_mask_one_token = torch.zeros((B, 1, text_trj_length, text_trj_length), dtype=torch.bool, device=mask_device)
        text_end_set = set()

        soi_input_idx = torch.where(input_ids == uni_prompting.sptids_dict['<|soi|>'].to(input_ids.device))[1].unique()
        eoi_input_idx = torch.where(input_ids == uni_prompting.sptids_dict['<|eoi|>'].to(input_ids.device))[1].unique()
        mmu_index = torch.where(input_ids == uni_prompting.sptids_dict['<|sot|>'].to(input_ids.device))[1].unique()
        act_index = torch.where(input_ids == uni_prompting.sptids_dict['<|act|>'].to(input_ids.device))[1].unique()

        #start traj generation -> text generation -> video generation
        # ==================== traj generation ==================
        if stage != "pretrain":
            past_key_values = None
            attention_mask_step_input = attention_mask[:, :, :act_index[-1]-action_len+1, :act_index[-1]-action_len+1]  # (8, 1, 932, 932)
            logits, past_key_values, hidden_outputs = self.nus_forward(inputs=cur_input[:, :act_index[-1]-action_len+1],
                                                                       attention_mask=attention_mask_step_input,
                                                                       past_key_values=past_key_values,
                                                                       gen_type='embed')  # hidden_outputs is a tuple of length 8, each (932, 2048)

            act_queries = self.action_queries(torch.arange(action_len)[None, ...].repeat(B, 1).to(cur_input.device))  # (8, 6, 2048)
            action_chunk = 0
            total_length += 1
            cur_input = act_queries[:, action_chunk].unsqueeze(1)  # (8, 1, 2048)
            attention_mask_step_input = torch.cat((attention_mask_step_input[:, :, -1].unsqueeze(1), attention_mask_one_token), -1)  # (8, 1, 1, 933)

            while(total_length < max_token):
                logits, past_key_values, hidden_outputs = self.nus_forward(inputs=cur_input,
                                                                            attention_mask=attention_mask_step_input,
                                                                            past_key_values=past_key_values,
                                                                            gen_type='embed')  # hidden_outputs becomes a tensor (8, 1, 2048)
                
                pred_trj.append(self.action_forward(hidden_outputs[:, -1])["pred"])
                if len(pred_trj) >= action_len:
                    break
                action_chunk += 1
                cur_input = act_queries[:, action_chunk].unsqueeze(1)
                attention_mask_step_input = torch.cat((attention_mask_step_input[:, :, -1].unsqueeze(2), attention_mask_one_token), -1)

            gt_tj = torch.stack(pred_trj, -2).to(input_embed.dtype)  # (8, 6, 2)
            gt_features = self.ego_pretrain_forward(gt_tj)  # (4, 6, 2048)  # NOTE: this needs the `ego_mlps_pretrain` from the pretrain stage
            input_embed[:, mmu_index[0]-action_len:mmu_index[0], :] = gt_features
            cur_input = input_embed

        # =================== text generation ============================
        attention_mask_step_input = attention_mask
        past_key_values = None
        while(total_length < input_len + max_text_token):      
            logits, past_key_values, hidden_outputs = self.nus_forward(inputs=cur_input,
                                                                       attention_mask=attention_mask_step_input,
                                                                       past_key_values=past_key_values,
                                                                       gen_type='embed')
            pred_logits = logits[:, -1, :config.model.showo.llm_vocab_size]  # (8, 972, 50295)  # (8, 972, 58498) -> (8, 58498)
            total_length += 1
            probs = pred_logits.softmax(dim=-1).argmax(-1)
            cur_input = self.showo.model.embed_tokens(probs[..., None]) # probs[..., None]  (8, 1, 2048)
            attention_mask_step_input = torch.cat((attention_mask_step_input[:,:, -1].unsqueeze(2), attention_mask_one_token), -1)
            gentext_token.append(probs) # list, each element is a tensor of length 8 #finally torch.stack(gentext_token,dim=-1)
            is_end = torch.where(uni_prompting.sptids_dict['<|eot|>'].to(input_embed.device) == gentext_token[-1])[-1]
            if is_end.numel() != 0:
                text_end_set.update(is_end.tolist())
        
        # ==================== generate frame =========================
        # follow show-o's t2i generation approach
        # replace the generated text into `input_ids` (B, L)
        gen_text_ids = torch.stack(gentext_token, -1)  # (8, 30)  # NOTE: everything up to here is normal; it can generate a text description, e.g.:' The vehicle should proceed straight, maintaining its lane while moving at a reduced speed. \n: \n: \n: \n: \n'
        frame_ids = torch.ones((B, 0), device=input_ids.device, dtype=input_ids.dtype)
        for i in range(Tp):
            cur_input_ids = torch.cat([
                                    input_ids[:, :soi_input_idx[Tp]],  # (8, 972)
                                    gen_text_ids,  # (8, 30)
                                    frame_ids,
                                    input_ids[:, soi_input_idx[Tp+i]:eoi_input_idx[Tp+i]+1] # (8, 450)
                                ],
                                dim=1)  # (8, 1452)
            # generate the first frame
            cur_attention_mask = create_attention_mask_for_nusc(cur_input_ids,  # (B,1,L,L)
                                                                pad_id=int(uni_prompting.sptids_dict['<|pad|>']),
                                                                soi_id=int(uni_prompting.sptids_dict['<|soi|>']),
                                                                eoi_id=int(uni_prompting.sptids_dict['<|eoi|>']),
                                                                rm_pad_in_image=True,
                                                                return_inverse_mask=True)  # (8, 1, 1452, 1452)
            cur_input_embeddings = self.showo.model.embed_tokens(cur_input_ids)
            cur_input_embeddings[:, :soi_input_idx[Tp]] = input_embed[:, :soi_input_idx[Tp]]  # bring in the ego status and cmd

            logits = self.nus_forward(inputs=cur_input_embeddings,
                                    attention_mask=cur_attention_mask,
                                    gen_type='frame')  # (8, 1452, 58498)
            logits = logits[:, -frame_num:, config.model.showo.llm_vocab_size + config.model.showo.num_new_special_tokens:-1]  # (8, 450, 8192)
            probs = logits[:, 1:-1].softmax(dim=-1).argmax(-1)  # (8, 448)
            cur_frame_ids = torch.cat([
                        uni_prompting.sptids_dict['<|soi|>'][None, ...].to(cur_input_ids.device).repeat(B, 1),
                        probs + config.model.showo.llm_vocab_size + config.model.showo.num_new_special_tokens,
                        uni_prompting.sptids_dict['<|eoi|>'][None, ...].to(cur_input_ids.device).repeat(B, 1)
                    ],
                    dim=-1)  # (8, 450)
            frame_ids = torch.cat([frame_ids, cur_frame_ids], dim=1)
            genframe_token.append(probs.detach())
        
            
        return (torch.stack(gentext_token, -1) if gentext_token is not None else None,
                torch.stack(genframe_token, -2).reshape(-1, frame_num-2) if len(genframe_token) > 0 is not None else None,
                torch.stack(pred_trj, -2) if pred_trj else None,
                )
    

    def navsim_gen(
        self,
        input_embed: torch.LongTensor = None,
        uncond_input_ids: torch.LongTensor = None,
        attention_mask=None,
        config=None,
        gen_frames=10, #10,
        action_len=8,
        uni_prompting=None,
        max_token=3000,
        max_text_token=0,#30, #200,
        Tp=2,
        input_ids=None,
        stage='pretrain',
        predefine_std=False,
        ** kwargs,
    ):
        # begin with all image token ids masked
        B = input_embed.shape[0]

        cur_input = input_embed
        attention_mask_step_input = attention_mask
        genframe_logits = []
        genframe_token = []
        pred_trj = []
        pred_trj_mu = []
        pred_trj_logits = []
        pred_trj_log_stds = []
        text_trj_length = 1
        total_length = cur_input.shape[1]
        input_len = cur_input.shape[1]
        past_key_values = None
        gen_type = 'frame'
        mask_device = attention_mask.device
        frame_num = 450
        attention_mask_one_frame = torch.zeros((B, 1, frame_num, frame_num),dtype=torch.bool,device=mask_device)
        attention_mask_one_token = torch.zeros((B, 1, text_trj_length, text_trj_length), dtype=torch.bool, device=mask_device)
        attention_mask_action_token = self.showo.model.embed_tokens(uni_prompting.sptids_dict['<|act|>'].to(input_embed.device))[None,...].repeat(B, 1, 1)
        act_queries = None

        # ==============================================================================
        soi_input_idx = torch.where(input_ids == uni_prompting.sptids_dict['<|soi|>'].to(input_ids.device))[1].unique()
        eoi_input_idx = torch.where(input_ids == uni_prompting.sptids_dict['<|eoi|>'].to(input_ids.device))[1].unique()
        mmu_index = torch.where(input_ids == uni_prompting.sptids_dict['<|sot|>'].to(input_ids.device))[1].unique()
        act_index = torch.where(input_ids == uni_prompting.sptids_dict['<|act|>'].to(input_ids.device))[1].unique()

        #start traj generation -> text generation -> video generation
        # ==================== traj generation ==================
        if stage != "pretrain":
            past_key_values = None
            attention_mask_step_input = attention_mask[:, :, :act_index[-1]-action_len+1, :act_index[-1]-action_len+1]  # (8, 1, 932, 932)
            logits, past_key_values, hidden_outputs = self.navsim_forward(inputs=cur_input[:, :act_index[-1]-action_len+1],
                                                                        attention_mask=attention_mask_step_input,
                                                                        past_key_values=past_key_values,
                                                                        gen_type='embed')  # hidden_outputs is a tuple of length 8, each (932, 2048)
            act_queries = self.action_queries(torch.arange(action_len)[None, ...].repeat(B, 1).to(cur_input.device))  # (8, 6, 2048)
            action_chunk = 0
            total_length += 1
            cur_input = act_queries[:, action_chunk].unsqueeze(1)  # (8, 1, 2048)
            attention_mask_step_input = torch.cat((attention_mask_step_input[:, :, -1].unsqueeze(1), attention_mask_one_token), -1)  # (8, 1, 1, 933)

            while(total_length < max_token):
                logits, past_key_values, hidden_outputs = self.navsim_forward(inputs=cur_input,
                                                                            attention_mask=attention_mask_step_input,
                                                                            past_key_values=past_key_values,
                                                                            gen_type='embed')  # hidden_outputs becomes a tensor (8, 1, 2048)
                action_pred = self.action_forward(hidden_outputs[:, -1], predefine_std=predefine_std)
                pred_trj.append(action_pred["pred"])  # action_pred["mu"] (8, 3)
                pred_trj_mu.append(action_pred["mu"])  # action_pred["mu"] (8, 3)
                pred_trj_logits.append(action_pred["log_prob"].detach())  # NOTE: no gradn  (8, 3)
                pred_trj_log_stds.append(action_pred["log_std"])  # (8, 3)
                if len(pred_trj) >= action_len:
                    break
                action_chunk += 1
                cur_input = act_queries[:, action_chunk].unsqueeze(1)
                attention_mask_step_input = torch.cat((attention_mask_step_input[:, :, -1].unsqueeze(2), attention_mask_one_token), -1)

            gt_tj = torch.stack(pred_trj, -2).to(input_embed.dtype)  # (8, 6, 2)
            gt_features = self.ego_pretrain_forward(gt_tj)  # (4, 6, 2048)  # NOTE: this needs the `ego_mlps_pretrain` from the pretrain stage
            input_embed[:, mmu_index[0]-action_len:mmu_index[0], :] = gt_features
            cur_input = input_embed

        # =================== text generation ============================

        # ==================== generate frame =========================
        # follow show-o's t2i generation approach
        # replace the generated text into `input_ids` (B, L)
        frame_ids = torch.ones((B, 0), device=input_ids.device, dtype=input_ids.dtype)
        for i in range(Tp):
            cur_input_ids = torch.cat([
                                    input_ids[:, :soi_input_idx[Tp]],  # (8, 972)
                                    frame_ids,
                                    input_ids[:, soi_input_idx[Tp+i]:eoi_input_idx[Tp+i]+1] # (8, 450)
                                ],
                                dim=1)  # (8, 1452)
            # generate the first frame
            cur_attention_mask = create_attention_mask_for_nusc(cur_input_ids,  # (B,1,L,L)
                                                                pad_id=int(uni_prompting.sptids_dict['<|pad|>']),
                                                                soi_id=int(uni_prompting.sptids_dict['<|soi|>']),
                                                                eoi_id=int(uni_prompting.sptids_dict['<|eoi|>']),
                                                                rm_pad_in_image=True,
                                                                return_inverse_mask=True)  # (8, 1, 1452, 1452)
            cur_input_embeddings = self.showo.model.embed_tokens(cur_input_ids)
            cur_input_embeddings[:, :soi_input_idx[Tp]] = input_embed[:, :soi_input_idx[Tp]]  # bring in the ego status and cmd

            logits = self.navsim_forward(inputs=cur_input_embeddings,
                                        attention_mask=cur_attention_mask,
                                        gen_type='frame')  # (8, 1452, 58498)
            logits = logits[:, -frame_num:, config.model.showo.llm_vocab_size + config.model.showo.num_new_special_tokens:-1]  # (8, 450, 8192)
            probs = logits[:, 1:-1].softmax(dim=-1).argmax(-1)  # (8, 448)
            cur_frame_ids = torch.cat([
                        uni_prompting.sptids_dict['<|soi|>'][None, ...].to(cur_input_ids.device).repeat(B, 1),
                        probs + config.model.showo.llm_vocab_size + config.model.showo.num_new_special_tokens,
                        uni_prompting.sptids_dict['<|eoi|>'][None, ...].to(cur_input_ids.device).repeat(B, 1)
                    ],
                    dim=-1)  # (8, 450)
            frame_ids = torch.cat([frame_ids, cur_frame_ids], dim=1)
            genframe_token.append(probs.detach())
            genframe_logits.append(logits[:, 1:-1].softmax(dim=-1).detach())
        
            
        return (torch.stack(genframe_token, -2).reshape(-1, frame_num-2) if len(genframe_token) > 0 else None,
                torch.stack(pred_trj_mu, -2) if pred_trj_mu else None,
                torch.stack(pred_trj_logits, 1) if pred_trj_logits else None,
                torch.stack(pred_trj_log_stds, 1) if pred_trj_log_stds else None,
                torch.stack(pred_trj, 1) if pred_trj else None,
                torch.stack(genframe_logits, 1) if len(genframe_logits) > 0 else None
                )


