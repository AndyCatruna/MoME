import torch
import torch.nn as nn
from utils import *
from mome import HierarchicalMOE
from evaluators import *
from train import MultiTaskMOETrainer
import numpy as np
import random
import os
from pytorch_metric_learning import losses

args = get_arguments()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(args.seed)
random.seed(args.seed)
torch.manual_seed(args.seed)

# =================== Data ===================
train_transform, test_transform = get_transforms(args)
train_loader, test_loader = get_dataloaders(args, train_transform, test_transform)

# =================== Model ===================
model = HierarchicalMOE(args)
print("MoME - Number of Parameters: " + str(count_parameters(model)))

model = nn.DataParallel(model)
model.to(device)

# =================== Helpers ===================
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr= args.lr / args.amplifier, max_lr=args.lr * args.amplifier, step_size_up=args.step_size, mode='exp_range', gamma=args.gamma, cycle_momentum=False)
criterion = (nn.CrossEntropyLoss(), losses.TripletMarginLoss(margin=args.margin), nn.CrossEntropyLoss(), nn.MSELoss())
trainer = MultiTaskMOETrainer(args, train_loader, device, optimizer, scheduler, criterion)
evaluator = PsymoEvaluator(args, test_loader, device)

# =================== Train ===================
if args.run_type == 'train':
	for epoch in range(args.epochs):
		print("Epoch: " + str(epoch))
		trainer.train(model)

		evaluator.evaluate(model)

		for name in evaluator.improved:
			save_weights(args, model, name)

if args.run_type == 'test':
	for checkpoint in sorted(os.listdir(args.load_checkpoint_path)):
		load_weights(model, os.path.join(args.load_checkpoint_path, checkpoint))
		evaluator.evaluate(model)

# =================== Results ===================
print("Best Results")
evaluator.print_final_results()
