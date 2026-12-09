import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from .augmentation import ToTensor
import torchvision.transforms as transforms
from sklearn.utils import compute_class_weight

def get_weights(info):
    temp_info = np.array(info)
    relevant_info = temp_info[:, 9:-1]
    
    weights = []
    for column in range(relevant_info.shape[1]):
        current_class = relevant_info[:, column]
        unique_classes = sorted(np.unique(current_class))
        class_weights = compute_class_weight(class_weight='balanced', classes=unique_classes, y=current_class)
        
        weights.append(class_weights)
    
    return weights

gender_dict = {'F': 0, 'M': 1}
min_bmi = 10
max_bmi = 40

class PsymoDataset(Dataset):
    def __init__(self, data_path, sequence_length=30, transform=None, train=False):
        self.train = train
        self.poses, self.info = self.initialize_data(data_path, sequence_length)
        self.info = self.process_labels(self.info)

        self.weights = get_weights(self.info)
        self.search_info = np.array(self.info)
        self.transform = transform
        self.to_tensor = ToTensor()
        print("Number of sequences: ", len(self.poses))

    def get_info(self, image_name):
        current_info = image_name.split('_')[0]
        
        return current_info

    def get_frame_num(self, image_name):
        frame_num = int(image_name.split('_')[1])

        return frame_num

    def balance_data(self, poses, info):
        # If there is identity with less than 48 sequences, duplicate sequences
        # until there are 48 sequences for each identity
        num_seq_per_id = {}
        for i in range(len(info)):
            current_id = info[i][0]
            if current_id not in num_seq_per_id:
                num_seq_per_id[current_id] = 1
            else:
                num_seq_per_id[current_id] += 1
        
        all_poses = []
        all_info = []

        for i in range(len(info)):
            current_id = info[i][0]
            if num_seq_per_id[current_id] == 48:
                all_poses.append(poses[i])
                all_info.append(info[i])
            else:
                num_seq_to_add = 48 - num_seq_per_id[current_id]
                for j in range(num_seq_to_add):
                    all_poses.append(poses[j + i])
                    all_info.append(info[j + i])
                
                num_seq_per_id[current_id] = 48
                all_poses.append(poses[i])
                all_info.append(info[i])
        
        return all_poses, all_info

    def initialize_data(self, data_path, sequence_length=30):
        data = pd.read_csv(data_path)
        data['run_id'] = data['image_name'].apply(lambda x: x.split(':')[3])

        all_poses = []
        all_info = []
        
        image_names = data['image_name']
        info = [self.get_info(image_name) for image_name in image_names]
        frame_nums = [self.get_frame_num(image_name) for image_name in image_names]

        data['info'] = info
        data['frame_num'] = frame_nums
        
        all_data = data.groupby('info', sort=False)
        for _, group in all_data:
            current_sequence = group.iloc[:, 27:-3].values.reshape(-1, 17, 3)

            if len(current_sequence) <= 20:
                continue

            all_poses.append(current_sequence)
            current_info_to_append = group.iloc[0, 1:27].values.tolist()

            # Modify age to run_id - needed it for evaluator
            current_info_to_append[6] = int(group.iloc[0]['run_id'])
            
            current_info_to_append.append(group.iloc[0]['info'])
            all_info.append(current_info_to_append)
        
        return all_poses, all_info

    def process_labels(self, info):
        for i in range(len(info)):
            current_info = info[i]
            current_info[7] = gender_dict[current_info[7]]
            current_bmi = current_info[8]
            current_info[8] = np.float32((current_bmi - min_bmi) / (max_bmi - min_bmi))
        
        return info
    
    def __len__(self):
        return len(self.poses)

    def __getitem__(self, idx):
        poses = self.poses[idx]
        info = self.info[idx]

        poses = np.float32(poses)
        if self.transform:
            poses = self.transform(poses)

        if self.train:
            poses = self.to_tensor(poses)
        else:
            poses = [self.to_tensor(sample_poses) for sample_poses in poses]

        output = {'pose': poses, 'label': info}

        return output

