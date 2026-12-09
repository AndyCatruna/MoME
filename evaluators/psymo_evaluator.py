import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

viewpoint_dict = {0: 180, 45: 225, 90: 270}
unique_variations = ['nm', 'bg', 'cl', 'wss', 'wsf', 'ph', 'txt']
unique_angles = [0, 45, 90, 180, 225, 270]
header = ['BFI_Openness', 'BFI_Conscientiousness', 'BFI_Extraversion', 'BFI_Agreeableness', 'BFI_Neuroticism', 'RSE', 'BPAQ_Hostility', 'BPAQ_VerbalAggression', 'BPAQ_Anger', 'BPAQ_PhysicalAggression', 'DASS_Depression', 'DASS_Anxiety', 'DASS_Stress', 'GHQ', 'OFER_ChronicFatigue', 'OFER_AcuteFatigue', 'OFER_Recovery']
id_header = ['ID_BFI_Opennes', 'ID_BFI_Conscientiousness', 'ID_BFI_Extraversion', 'ID_BFI_Agreeableness', 'ID_BFI_Neuroticism', 'ID_RSE', 'ID_BPAQ_Hostility', 'ID_BPAQ_VerbalAggression', 'ID_BPAQ_Anger', 'ID_BPAQ_PhysicalAggression', 'ID_DASS_Depression', 'ID_DASS_Anxiety', 'ID_DASS_Stress', 'ID_GHQ', 'ID_OFER_ChronicFatigue', 'ID_OFER_AcuteFatigue', 'ID_OFER_Recovery']
        
class PsymoEvaluator():
    def __init__(self, args, data_loader, device):
        self.args = args
        self.device = device
        self.data_loader = data_loader
        self.maximum_f1 = np.zeros((len(unique_variations), len(unique_angles), 17))
        self.id_maximum_f1 = np.zeros(17)
        
        self.maximum_identification_accuracy = np.zeros((7, 6, 6))

        self.maximum_gender_f1 = np.zeros((len(unique_variations), len(unique_angles)))
        
        self.maximum_bmi_mae = np.ones((len(unique_variations), len(unique_angles))) * 1000

        self.identification_dataframe = None
        self.gender_dataframe = None
        self.bmi_dataframe = None
        self.improved = []

    def get_predictions(self, model, data_loader):
        model.eval()

        # Shape - (17, num_samples)
        with torch.no_grad():
            all_personality_predictions = [[] for _ in range(17)]
            all_personality_labels = [[] for _ in range(17)]
            
            all_predicted_embeddings = []
            all_label_identities = []

            all_predicted_genders = []
            all_label_genders = []

            all_predicted_bmis = []
            all_label_bmis = []

            all_personality_outputs = [[] for _ in range(17)]
            all_variations = []
            all_angles = []
            all_run_ids = []

            for data in data_loader:
                if self.args.test_augmentations:
                    num_samples = len(data['pose'])
                    poses = data['pose'][0].to(self.device)
                    bsz = poses.shape[0]
                    for i in range(1, num_samples):
                        poses = torch.cat((poses, data['pose'][i].to(self.device)), dim=0)
                else:
                    poses = data['pose'].to(self.device)

                identities = data['label'][0]
                all_label_identities.extend(identities.cpu().numpy())

                genders = data['label'][7]
                all_label_genders.extend(genders.cpu().numpy())

                bmis = data['label'][8]
                all_label_bmis.extend(bmis.cpu().numpy())

                current_labels = data['label'][9:-1]
                variations = data['label'][2]
                viewpoint = data['label'][1]
                direction = data['label'][3]
                run_id = data['label'][6]

                # Transform viewpoint to angle by looking up in dictionary if index of direction is 1
                for i in range(len(direction)):
                    if direction[i] == 1:
                        viewpoint[i] = viewpoint_dict[viewpoint[i].item()]
                
                all_angles.extend(viewpoint.cpu().numpy())
                all_variations.extend(variations)
                all_run_ids.extend(run_id.cpu().numpy())

                # Check if model returns gate scores
                outputs = model(poses, return_gate_scores=True)
                if len(outputs) == 5:
                    embeddings, personality_output, gender_output, bmi_output, _ = outputs
                else:
                    embeddings, personality_output, gender_output, bmi_output = outputs
                
                if self.args.predict_personality:
                    for i in range(len(personality_output)):
                        # Get label of the highest value
                        current_output = personality_output[i]
                        if self.args.test_augmentations:
                            current_output = torch.mean(current_output.view(num_samples, bsz, -1), dim=0)
                        
                        all_personality_outputs[i].extend(current_output.cpu().numpy())
                        all_personality_predictions[i].extend(torch.argmax(current_output, dim=-1).cpu().numpy())
                        all_personality_labels[i].extend(current_labels[i].cpu().numpy())
                
                if self.args.test_augmentations:
                    if self.args.predict_id:
                        embeddings = torch.mean(embeddings.view(num_samples, bsz, -1), dim=0)
                    if self.args.predict_gender:
                        gender_output = torch.mean(gender_output.view(num_samples, bsz, -1), dim=0)
                    if self.args.predict_bmi:
                        bmi_output = torch.mean(bmi_output.view(num_samples, bsz, -1), dim=0)

                if self.args.predict_id:
                    all_predicted_embeddings.extend(embeddings.cpu().numpy())
                if self.args.predict_gender:
                    all_predicted_genders.extend(gender_output.cpu().numpy())
                if self.args.predict_bmi:
                    all_predicted_bmis.extend(bmi_output.cpu().numpy())

        return all_personality_predictions, all_personality_labels, all_personality_outputs, all_predicted_embeddings, all_label_identities, all_predicted_genders, all_label_genders, all_predicted_bmis, all_label_bmis, all_angles, all_variations, all_run_ids
    
    def compute_results(self, predictions, labels, angles, variations):
        f1_scores = np.zeros((len(np.unique(variations)), len(np.unique(angles)), len(header)))

        for i, variation in enumerate(unique_variations):
            for j, angle in enumerate(unique_angles):
                for k in range(len(predictions)):
                    indices = np.where((variations == variation) & (angles == angle))
                    
                    f1_scores[i, j, k] = np.round(f1_score(labels[k][indices], predictions[k][indices], average='weighted', zero_division=0) * 100, 3)

        # Create dataframe
        df = pd.DataFrame([np.mean(f1_scores, axis=(0, 1))], columns=header)
        print("=" * 150)
        print("Personality")
        print(df)
        print("=" * 150)

        return f1_scores

    def update_maximum_f1(self, f1_scores, id_f1_scores):
        # Update maximum results
        for i in range(len(header)):
            current_class_f1 = np.mean(f1_scores[:, :, i]) + id_f1_scores[i]
            current_class_max_f1 = np.mean(self.maximum_f1[:, :, i]) + self.id_maximum_f1[i]

            if current_class_max_f1 < current_class_f1:
                self.maximum_f1[:, :, i] = f1_scores[:, :, i]
                self.id_maximum_f1[i] = id_f1_scores[i]
                self.improved.append(header[i])

    def compute_id_results(self, outputs, labels, identities):
        per_id_pred = {}
        per_id_label = {}

        for i in range(len(outputs)):
            outputs[i] = np.array(outputs[i])

        for j in range(len(identities)):        
            for i in range(len(outputs)):
                if identities[j] not in per_id_pred:
                    per_id_pred[identities[j]] = [[] for _ in range(17)]
                    per_id_label[identities[j]] = [[] for _ in range(17)]

                    per_id_pred[identities[j]][i] = outputs[i][j]
                    per_id_label[identities[j]][i] = labels[i][j]
                else:
                    if len(per_id_pred[identities[j]][i]) == 0:
                        per_id_pred[identities[j]][i] = outputs[i][j]
                        per_id_label[identities[j]][i] = labels[i][j]
                    else:
                        per_id_pred[identities[j]][i] += outputs[i][j]

        unique_ids = sorted(np.unique(identities))
        predictions = [[] for _ in range(17)]
        new_labels = [[] for _ in range(17)]

        for key in unique_ids:
            for i in range(len(per_id_pred[key])):
                per_id_pred[key][i] = np.argmax(per_id_pred[key][i])
                predictions[i].append(per_id_pred[key][i])
                new_labels[i].append(per_id_label[key][i])

        predictions = np.array(predictions)
        new_labels = np.array(new_labels)

        f1_scores = []
        for i in range(len(predictions)):
            f1_scores.append(np.round(f1_score(new_labels[i], predictions[i], average='weighted', zero_division=0) * 100, 3))

        df = pd.DataFrame([f1_scores], columns=id_header)
        print("=" * 150)
        print(df)
        print("=" * 150)

        return np.array(f1_scores)

    def get_identitfication_accuracy(self, embeddings, identities, viewpoints, scenarios, run_ids):
        accuracies = np.zeros((7, 6, 6))

        scenarios = np.array([unique_variations.index(variation) for variation in scenarios])

        for scenario in range(7):
            for probe_angle in unique_angles:
                for gallery_angle in unique_angles:
                    if probe_angle == gallery_angle:
                        continue
        
                    gallery_indices = (viewpoints == gallery_angle) & (scenarios == 0) & (run_ids == 0)
        
                    if scenario == 0:
                        # The only scenario with run_id 1
                        probe_indices = (viewpoints == probe_angle) & (scenarios == scenario) & (run_ids == 1)
                    else:
                        probe_indices = (viewpoints == probe_angle) & (scenarios == scenario) & (run_ids == 0)

                    gallery_embeddings = embeddings[gallery_indices]
                    gallery_targets = identities[gallery_indices]
                    probe_embeddings = embeddings[probe_indices]
                    probe_targets = identities[probe_indices]

                    classifier = KNeighborsClassifier(n_neighbors=1, metric='minkowski')
                    classifier.fit(gallery_embeddings, gallery_targets)

                    predictions = classifier.predict(probe_embeddings)

                    current_acc = np.sum(predictions == probe_targets) / len(probe_targets)

                    accuracies[scenario, unique_angles.index(probe_angle), unique_angles.index(gallery_angle)] = current_acc

        per_probe_accuracies = np.sum(accuracies, axis=2) / 5

        per_scenario_accuracies = np.mean(per_probe_accuracies, axis=1)
        accuracy_avg = np.mean(per_scenario_accuracies)


        # For printing
        print_accuracies = np.concatenate((per_probe_accuracies, np.expand_dims(per_scenario_accuracies, axis=1)), axis=1)
        scenario_index = ['NM', 'BG', 'CL', 'WSS', 'WSF', 'PH', 'TXT']
        dataframe = pd.DataFrame(print_accuracies)
        dataframe.set_index([scenario_index], inplace=True)
        angles = [str(angle) for angle in unique_angles]
        angles += ['Mean']
        dataframe.columns = angles

        print("=" * 150)
        print("Identification")
        print(dataframe.to_string())
        print("=" * 150)

        if accuracy_avg > np.mean(self.maximum_identification_accuracy):
            self.maximum_identification_accuracy = per_probe_accuracies
            self.identification_dataframe = dataframe

        return accuracy_avg

    def get_gender_f1(self, outputs, labels, angles, variations):
        f1_scores = np.zeros((len(np.unique(variations)), len(np.unique(angles))))
        
        predictions = []
        for i in range(len(outputs)):
            predictions += [np.argmax(outputs[i], axis=-1)]
        
        predictions = np.array(predictions)
            
        for i, variation in enumerate(unique_variations):
            for j, angle in enumerate(unique_angles):
                indices = np.where((variations == variation) & (angles == angle))

                f1_scores[i, j] = np.round(f1_score(labels[indices], predictions[indices], average='weighted', zero_division=0) * 100, 3)

        per_scenario_f1 = np.mean(f1_scores, axis=1)
        mean_f1 = np.mean(per_scenario_f1)


        print_f1 = np.concatenate((f1_scores, np.expand_dims(per_scenario_f1, axis=1)), axis=1)
        dataframe = pd.DataFrame(print_f1)
        dataframe.set_index([unique_variations], inplace=True)
        angles = [str(angle) for angle in unique_angles]
        angles += ['Mean']
        dataframe.columns = angles

        print("=" * 150)
        print("Gender")
        print(dataframe.to_string())
        print("=" * 150)

        if mean_f1 > np.mean(self.maximum_gender_f1):
            self.maximum_gender_f1 = per_scenario_f1
            self.gender_dataframe = dataframe

        return mean_f1

    def denormalize(self, predictions, labels, min_bmi=10, max_bmi=40):
        for i in range(len(predictions)):
            predictions[i] = predictions[i] * (max_bmi - min_bmi) + min_bmi
            labels[i] = labels[i] * (max_bmi - min_bmi) + min_bmi
        
        return predictions, labels

    def get_bmi_mae(self, predictions, labels, angles, variations):
        predictions, labels = self.denormalize(predictions, labels)

        mae = np.zeros((len(np.unique(variations)), len(np.unique(angles))))

        for i, variation in enumerate(unique_variations):
            for j, angle in enumerate(unique_angles):
                indices = np.where((variations == variation) & (angles == angle))

                mae[i, j] = np.round(np.mean(np.abs(predictions[indices] - labels[indices])), 3)

        per_scenario_mae = np.mean(mae, axis=1)
        mean_mae = np.mean(per_scenario_mae)
        
        print_mae = np.concatenate((mae, np.expand_dims(per_scenario_mae, axis=1)), axis=1)
        dataframe = pd.DataFrame(print_mae)
        dataframe.set_index([unique_variations], inplace=True)
        angles = [str(angle) for angle in unique_angles]
        angles += ['Mean']
        dataframe.columns = angles

        print("=" * 150)
        print("BMI")
        print(dataframe.to_string())
        print("=" * 150)
        
        if mean_mae < np.mean(self.maximum_bmi_mae):
            self.maximum_bmi_mae = per_scenario_mae
            self.bmi_dataframe = dataframe

        return mean_mae

    def evaluate(self, model):
        self.improved = []
        personality_predictions, personality_labels, personality_outputs, predicted_embeddings, label_identities, predicted_genders, label_genders, predicted_bmis, label_bmis, angles, variations, run_ids = self.get_predictions(model, self.data_loader)
        
        personality_predictions = np.array(personality_predictions)
        personality_labels = np.array(personality_labels)
        
        predicted_embeddings = np.array(predicted_embeddings)
        label_identities = np.array(label_identities)

        predicted_genders = np.array(predicted_genders)
        label_genders = np.array(label_genders)

        predicted_bmis = np.array(predicted_bmis)
        label_bmis = np.array(label_bmis)

        angles = np.array(angles)
        variations = np.array(variations)
        run_ids = np.array(run_ids)

        if self.args.predict_personality:
            f1_scores = self.compute_results(personality_predictions, personality_labels, angles, variations)
            id_f1_scores = self.compute_id_results(personality_outputs, personality_labels, label_identities)
            self.update_maximum_f1(f1_scores, id_f1_scores)

        if self.args.predict_id:
            accuracy_avg = self.get_identitfication_accuracy(predicted_embeddings, label_identities, angles, variations, run_ids)

        if self.args.predict_gender:
            mean_gender_f1 = self.get_gender_f1(predicted_genders, label_genders, angles, variations)

        if self.args.predict_bmi:
            mean_bmi_mae = self.get_bmi_mae(predicted_bmis, label_bmis, angles, variations)

        log_dict = {}

        if self.args.predict_personality:
            log_dict['personality_mean_f1'] = np.mean(self.maximum_f1)
            log_dict['personality_id_mean_f1'] = np.mean(self.id_maximum_f1)
        
        if self.args.predict_id:
            log_dict['identification_accuracy'] = np.mean(self.maximum_identification_accuracy)
        
        if self.args.predict_gender:
            log_dict['gender_f1'] = np.mean(self.maximum_gender_f1)
        
        if self.args.predict_bmi:
            log_dict['bmi_mae'] = np.mean(self.maximum_bmi_mae)

        return log_dict

    def print_final_f1(self, f1_scores):
        # Print results
        print("Final F1 Scores")
        for i, variation in enumerate(unique_variations):
            print("Variation: " + variation)
            # Switch axis
            print_f1_scores = np.swapaxes(f1_scores[i], 0, 1)
            mean_f1_scores = np.mean(print_f1_scores, axis=1)
            columns = unique_angles + ['Mean']
            print_f1_scores = np.concatenate((print_f1_scores, mean_f1_scores.reshape(-1, 1)), axis=1)

            current_df = pd.DataFrame(print_f1_scores, columns=columns, index=header)
            print(current_df)

            print("Mean F1: " + str(np.round(np.mean(mean_f1_scores), 3)))
            print("=" * 150)
        
        print("Overall F1: " + str(np.round(np.mean(f1_scores), 3)))

    def print_id_final_f1(self, f1_scores):
            print("Final ID F1 Scores")
            for i in range(len(header)):
                print(id_header[i] + ": " + str(np.round(f1_scores[i], 3)))
            
            print("Mean ID F1: " + str(np.round(np.mean(f1_scores), 3)))

    def print_final_results(self):
        if self.args.predict_personality:
            print("=" * 150)
            print("Personality")
            self.print_final_f1(self.maximum_f1)
            self.print_id_final_f1(self.id_maximum_f1)
            print("=" * 150, end="\n\n")

        if self.args.predict_id:
            print("=" * 150)
            print("Identification")
            print(self.identification_dataframe.to_string())
            print("Mean: " + str(np.round(np.mean(self.maximum_identification_accuracy), 3)))
            print("=" * 150, end="\n\n")

        if self.args.predict_gender:
            print("=" * 150)
            print("Gender")
            print(self.gender_dataframe.to_string())
            print("Mean: " + str(np.round(np.mean(self.maximum_gender_f1), 3)))
            print("=" * 150, end="\n\n")

        if self.args.predict_bmi:
            print("=" * 150)
            print("BMI")
            print(self.bmi_dataframe.to_string())
            print("Mean: " + str(np.round(np.mean(self.maximum_bmi_mae), 3)))
            print("=" * 150, end="\n\n")
