import models
import time
import torch
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def build_model(model_name):
    if model_name == 'F3Net':
        model = models.Det_F3_Net()
    if model_name == 'NPR':
        model = models.resnet50_npr()
    if model_name == 'STIL':
        model = models.Det_STIL()
    if model_name == 'XCLIP_DeMamba':
        model = models.XCLIP_DeMamba()
    if model_name == 'CLIP_DeMamba':
        model = models.CLIP_DeMamba()
    if model_name == 'XCLIP':
        model = models.XCLIP()
    if model_name == 'CLIP':
        model = models.CLIP_Base()
    if model_name == 'ViT_B_MINTIME':
        model = models.ViT_B_MINTIME()
    return model


def eval_model(cfg, model, val_loader, loss_ce, val_batch_size):
    model.eval()
    outpred_list = []
    gt_label_list = []
    video_list = []
    val_loss = 0.0
    num_batches = 0
    print('******** Start Testing. ********')

    with torch.no_grad():
        for _, input, target, binary_label, video_id in tqdm(
            val_loader, desc='Validation', total=len(val_loader)
        ):
            input = input[:, 0]
            var_input = input.float().cuda()
            var_target = target.contiguous().cuda()
            var_binary_target = binary_label.contiguous().cuda()

            logit = model(var_input)
            loss_value = loss_ce(logit, var_binary_target)

            val_loss += loss_value.item()
            num_batches += 1
            outpred_list.append(logit[:, 0].sigmoid().cpu().detach().numpy())
            gt_label_list.append(var_target.cpu().detach().numpy())
            video_list.append(video_id)

    outpred = np.concatenate(outpred_list, 0)
    gt_label = np.concatenate(gt_label_list, 0)
    video_list = np.concatenate(video_list, 0)
    pred_labels = [1 if item > 0.5 else 0 for item in outpred]
    true_labels = np.argmax(gt_label, axis=1)
    pred_accuracy = accuracy_score(true_labels, pred_labels)
    return pred_accuracy, video_list, pred_labels, true_labels, outpred


def train_one_epoch(
    cfg, model, loss_ce, scheduler, optimizer, epochID, max_epoch, max_acc,
    train_loader, val_loader, snapshot_path
):
    model.train()
    train_loss = 0.0
    num_train_batches = 0

    scheduler.step()
    start_time = time.time()
    pbar = tqdm(total=cfg['bath_per_epoch'])
    for batchID, (_, input, target, binary_label) in enumerate(train_loader):
        if batchID > cfg['bath_per_epoch']:
            break
        input = input[:, 0].float()
        var_input = input.cuda()
        var_binary_target = binary_label.contiguous().cuda()

        optimizer.zero_grad()
        logit = model(var_input)
        loss_value = loss_ce(logit, var_binary_target)
        loss_value.backward()
        optimizer.step()

        train_loss += loss_value.item()
        num_train_batches += 1
        pbar.set_postfix(loss=train_loss / num_train_batches)
        pbar.update(1)
        del loss_value
    pbar.close()

    train_loss = train_loss / max(num_train_batches, 1)

    if (epochID + 1) % 1 == 0:
        pred_accuracy, video_id, pred_labels, true_labels, outpred = eval_model(
            cfg, model, val_loader, loss_ce, cfg['val_batch_size']
        )

        torch.save(
            {'epoch': epochID + 1, 'model_state_dict': model.state_dict()},
            snapshot_path + '/last.pth',
        )

        if pred_accuracy > max_acc:
            max_epoch, max_acc = epochID, pred_accuracy
            torch.save(
                {'epoch': epochID + 1, 'model_state_dict': model.state_dict()},
                snapshot_path + '/best_acc.pth',
            )

        df_result = pd.DataFrame({
            'data_path': video_id,
            'predicted_label': pred_labels,
            'actual_label': true_labels,
            'predicted_prob': outpred,
        })

        temp_result_txt = snapshot_path + '/Epoch_' + str(epochID) + '_accuracy.txt'
        true = df_result['actual_label']
        prob = df_result['predicted_prob']
        auc = roc_auc_score(true, prob)
        ap = average_precision_score(true, prob)
        with open(temp_result_txt, 'w') as file:
            file.write(f'Accuracy: {pred_accuracy:.2%}\n')
            file.write(f'AUC: {auc:.2%}\n')
            file.write(f'AP: {ap:.2%}\n')

            data_paths = df_result['data_path'].astype(str)
            generator_names = sorted(set(
                path.split('/')[0]
                for path in data_paths
                if not path.startswith('real')
            ))
            for name in generator_names:
                condition = data_paths.str.startswith(name + '/')
                if not condition.any():
                    continue
                temp_df = df_result[condition]
                temp_acc = accuracy_score(temp_df['actual_label'], temp_df['predicted_label'])
                file.write(f'{name}, Acc: {temp_acc}\n')

            real_condition = data_paths.str.startswith('real')
            if real_condition.any():
                temp_df = df_result[real_condition]
                real_acc = accuracy_score(temp_df['actual_label'], temp_df['predicted_label'])
                file.write(f'real, Acc: {real_acc}\n')

        print('*****Average Training loss', str(train_loss), '*****\n')
        print(
            '*****Epoch', str(epochID), '*****Acc ', str(pred_accuracy), '*****',
            '\n', '*****Max acc epoch', str(max_epoch), '*****Acc ', str(max_acc), '*****\n'
        )

    end_time = time.time()
    return max_epoch, max_acc, end_time - start_time
