import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from einops.layers.torch import Rearrange
from einops import rearrange, repeat

class PatchEmbedding(nn.Module):
    def __init__(self, *, dim, dim_out, patch_size):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size * dim, dim_out)

    def forward(self, fmap):
        p = self.patch_size
        fmap = rearrange(fmap, 'b len (joint patch) c -> b len joint (c patch)', patch=p)

        fmap = self.proj(fmap)
        return fmap

class SpatialAttention(nn.Module):
    def __init__(self, args, d_model, nheads, num_patches, depth):
        super().__init__()

        self.to_embedding = Rearrange('b len joint c -> (b len) joint c')

        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model))

        spatial_encoder_layer = TransformerEncoderLayer(d_model=d_model, nhead=nheads, dim_feedforward=d_model * args.mlp_amplifier, dropout=args.dropout, batch_first=True, norm_first=True, activation='gelu') 
        self.spatial_transformer = TransformerEncoder(spatial_encoder_layer, num_layers=depth)

        self.rearrange_back = Rearrange('(b len) joint c -> b len joint c', len=args.sequence_length)

        self.norm = nn.LayerNorm(normalized_shape=d_model)

        self.use_residual = args.residual
        self.residual = lambda x: x

    def forward(self, x):
        x = self.to_embedding(x)

        if self.use_residual:
            res = self.residual(x)

        x += self.spatial_pos_embed

        x = self.spatial_transformer(x)

        x = self.norm(x)

        if self.use_residual:
            x += res

        x = self.rearrange_back(x)

        return x

class TemporalAttention(nn.Module):
    def __init__(self, args, d_model, nheads, stage_depth, num_patches):
        super().__init__()

        self.to_embedding = Rearrange('b len joint c -> (b joint) len c')

        length = args.sequence_length + 1
        self.temporal_cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.rearrange_result = Rearrange('(b joint) len c -> b len (joint c)', len=length, joint=num_patches)
        
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, length, d_model))

        encoder_layer = TransformerEncoderLayer(d_model=d_model, nhead=nheads, dim_feedforward=d_model * args.mlp_amplifier, dropout=args.dropout, batch_first=True, norm_first=True, activation='gelu') 
        self.transformer = TransformerEncoder(encoder_layer, num_layers=stage_depth)

        self.rearrange_back = Rearrange('(b joint) len c -> b len joint c', len=args.sequence_length, joint=num_patches)

        self.norm = nn.LayerNorm(d_model)

        self.use_residual = args.residual
        self.residual = lambda x: x

    def forward(self, x):
        x = self.to_embedding(x)

        if self.use_residual:
            res = self.residual(x)

        b, _, _ = x.shape
        cls_tokens = repeat(self.temporal_cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat([cls_tokens, x], dim=1)

        x += self.temporal_pos_embed
        x = self.transformer(x)
        x = self.norm(x)
        
        ret = self.rearrange_result(x)[:, 0]
        x = x[:, 1:]
        
        if self.use_residual:
            x += res

        x = self.rearrange_back(x)
        
        return x, ret

class StageModule(nn.Module):
    def __init__(self, args, stage_number, input_dim, d_model, nheads, depth):
        super().__init__()

        self.patch_embedding = PatchEmbedding(dim=input_dim, dim_out=d_model, patch_size=args.patch_size[stage_number])
        self.spatial_module = SpatialAttention(args, d_model=d_model, nheads=nheads, num_patches=args.num_patches[stage_number], depth=depth)
        self.temporal_module = TemporalAttention(args, d_model=d_model,  nheads=nheads, num_patches=args.num_patches[stage_number], stage_depth=depth)
        
        if stage_number == 3:
            self.spatial_module = nn.Identity()

        self.aggregate = args.aggregate
        self.stage_number = stage_number

        self.use_residual = args.residual
        self.residual = lambda x: x

    def forward(self, x):

        x = self.patch_embedding(x)

        x = self.spatial_module(x)

        x, ret = self.temporal_module(x)

        return x, ret

class StageGateModule(nn.Module):
    def __init__(self, args, stage_number, input_dim, d_model, nheads, depth):
        super().__init__()
        self.args = args

        num_experts = args.num_stage_experts[stage_number]
        self.expert = StageModule(args, stage_number, input_dim, d_model, nheads, depth)
        self.gate = nn.Linear(d_model * args.num_patches[stage_number], num_experts)
    
    def forward(self, x):
        _, ret = self.expert(x)
        raw_scores = self.gate(ret)

        if self.args.expert_dropout > 0:
            raw_scores = F.dropout(raw_scores, p=self.args.expert_dropout, training=self.training)

        gate_scores = F.softmax(raw_scores, dim = 1)

        return gate_scores
    
class StageExpertModule(nn.Module):
    def __init__(self, args, stage_number, input_dim, d_model, nheads, depth):
        super().__init__()

        self.expert = StageModule(args,
                                stage_number,
                                input_dim,
                                d_model,
                                nheads,
                                depth)

    def forward(self, x):
        return self.expert(x)

class StageMOE(nn.Module):
    def __init__(self, args, stage_number):
        super().__init__()
        self.args = args

        num_tasks = 0
        if args.predict_personality:
            num_tasks += 17
        if args.predict_gender:
            num_tasks += 1
        if args.predict_bmi:
            num_tasks += 1
        if args.predict_id:
            num_tasks += 1

        if stage_number == 0:
            input_dim = 2
        else:
            input_dim = args.dim_size[stage_number - 1] * args.expert_size_amplifier

        self.experts = nn.ModuleList([StageExpertModule(
            args, 
            stage_number, 
            input_dim=input_dim,
            d_model=args.dim_size[stage_number] * args.expert_size_amplifier,
            nheads=args.nheads[stage_number] * args.expert_size_amplifier,
            depth=args.stage_depths[stage_number] * args.expert_size_amplifier,
            ) for _ in range(args.num_stage_experts[stage_number])])
        
        self.task_gates = nn.ModuleList([StageGateModule(
            args,
            stage_number,
            input_dim=input_dim,
            d_model=args.dim_size[stage_number] * args.gate_size_amplifier,
            nheads=args.nheads[stage_number] * args.gate_size_amplifier,
            depth=args.stage_depths[stage_number] * args.gate_size_amplifier,     
            ) for _ in range(num_tasks)])
        

        self.main_gate = StageGateModule(
            args,
            stage_number,
            input_dim=input_dim,
            d_model=args.dim_size[stage_number],
            nheads=args.nheads[stage_number],
            depth=args.stage_depths[stage_number],
        )

    def forward(self, x, return_gate_scores=False):
        expert_main_outputs = []
        expert_return_outputs = []
        for expert in self.experts:
            expert_main_output, expert_return_output = expert(x)

            expert_main_outputs += [expert_main_output]
            expert_return_outputs += [expert_return_output]

        expert_main_outputs = torch.stack(expert_main_outputs, dim=1)
        expert_return_outputs = torch.stack(expert_return_outputs, dim=1)

        task_gate_outputs = []
        for task_gate in self.task_gates:
            task_gate_outputs += [task_gate(x)]

        task_gate_outputs = torch.stack(task_gate_outputs, dim=1)

        main_gate_output = self.main_gate(x)

        combined_main_output = torch.sum(
            expert_main_outputs * main_gate_output.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
            dim=1
        )

        gate_weights = task_gate_outputs.permute(0, 2, 1)
        gate_weights = gate_weights.unsqueeze(-1)
        expert_outputs = expert_return_outputs.unsqueeze(2)

        combined_return_output = torch.sum(
            expert_outputs * gate_weights,
            dim=1
        )

        if return_gate_scores:
            return combined_main_output, combined_return_output, task_gate_outputs
        
        return combined_main_output, combined_return_output

class TaskClassifier(nn.ModuleList):
    def __init__(self, args, in_features, out_features):
        super().__init__()
        self.args = args

        self.classifier = nn.Sequential(
            nn.Linear(in_features, args.embedding_size),
            nn.GELU(),
            nn.Linear(args.embedding_size, out_features)
        )

    def forward(self, x):
        return self.classifier(x)

class HierarchicalMOE(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args

        args.num_stage_experts = [args.num_experts, args.num_experts, args.num_experts, args.num_experts]

        self.bn = nn.Sequential(
                Rearrange('b len joint c -> b c len joint'),
                nn.BatchNorm2d(2),
                Rearrange('b c len joint -> b len joint c')
        )

        self.layers = nn.ModuleList([])

        self.output_size = 0
        for i, _ in enumerate(args.stage_depths):
            self.layers.append(StageMOE(
                args, 
                stage_number=i,
            ))

            self.output_size += args.dim_size[i] * args.num_patches[i] * args.expert_size_amplifier

        self.rearrange = Rearrange('b period emb -> b emb period')

        if args.predict_personality:
            self.BFI_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 4) for _ in range(5)])
            self.RSE_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 3) for _ in range(1)])
            self.BPAQ_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 4) for _ in range(4)])
            self.DASS_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 5) for _ in range(3)])
            self.GHQ_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 3) for _ in range(1)])
            self.OFER_classifiers = nn.ModuleList([TaskClassifier(args, self.output_size, 4) for _ in range(3)])
        
        if args.predict_gender:
            self.gender_classifier = TaskClassifier(args, self.output_size, 2)
        
        if args.predict_bmi:
            self.bmi_estimator = TaskClassifier(args, self.output_size, 1)
        
        if args.predict_id:
            self.id_projection = nn.Linear(
                in_features = self.output_size,
                out_features = args.projection_size,
            )

    def forward(self, x, return_gate_scores=False):
        x = self.bn(x)
        all_ret = []
        all_gate_scores = []
        for i, layer in enumerate(self.layers):
            if return_gate_scores:
                x, ret, gate_scores = layer(x, return_gate_scores=True)
                all_gate_scores.append(gate_scores)
            else:
                x, ret = layer(x, return_gate_scores=False)
            all_ret += [ret]

        x = torch.cat(all_ret, dim=2)

        personality_output = None
        gender_output = None
        bmi_output = None
        id_output = None

        x_index = 0
        if self.args.predict_personality:
            BFI_outputs = []
            for i in range(5):
                BFI_output = self.BFI_classifiers[i](x[:, x_index])
                BFI_outputs.append(BFI_output)
                x_index += 1
            
            RSE_outputs = []
            for i in range(1):
                RSE_output = self.RSE_classifiers[i](x[:, x_index])
                RSE_outputs.append(RSE_output)
                x_index += 1
            
            BPAQ_outputs = []
            for i in range(4):
                BPAQ_output = self.BPAQ_classifiers[i](x[:, x_index])
                BPAQ_outputs.append(BPAQ_output)
                x_index += 1
            
            DASS_outputs = []
            for i in range(3):
                DASS_output = self.DASS_classifiers[i](x[:, x_index])
                DASS_outputs.append(DASS_output)
                x_index += 1
            
            GHQ_outputs = []
            for i in range(1):
                GHQ_output = self.GHQ_classifiers[i](x[:, x_index])
                GHQ_outputs.append(GHQ_output)
                x_index += 1
            
            OFER_outputs = []
            for i in range(3):
                OFER_output = self.OFER_classifiers[i](x[:, x_index])
                OFER_outputs.append(OFER_output)
                x_index += 1
            
            personality_output = BFI_outputs + RSE_outputs + BPAQ_outputs + DASS_outputs + GHQ_outputs + OFER_outputs
        
        if self.args.predict_gender:
            gender_output = self.gender_classifier(x[:, x_index])
            x_index += 1
        
        if self.args.predict_bmi:
            bmi_output = self.bmi_estimator(x[:, x_index])
            x_index += 1


        if self.args.predict_id:
            id_projection = self.id_projection(x[:, x_index])
            id_output = F.normalize(id_projection)
        
        if return_gate_scores:
            return id_output, personality_output, gender_output, bmi_output, all_gate_scores
        
        return id_output, personality_output, gender_output, bmi_output
   
