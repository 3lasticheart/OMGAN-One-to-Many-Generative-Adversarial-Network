import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score

cm_info_train = []
cm_info_val = []
cm_info_test = []


def label2onehot(labels, dim):
    batch_size = labels.size(0)
    out = torch.zeros(batch_size, dim)
    out[np.arange(batch_size), labels.long()] = 1
    return out


def channel_label(label, batch_size, dim):
    batch_size = batch_size
    out = torch.zeros(batch_size, dim)
    for i in out:
        if label == "t1tot1":
            i[0] = 1
        elif label == "t1tot1ce":
            i[1] = 1
        elif label == "t1tot2":
            i[2] = 1
        elif label == "t1cetot1ce":
            i[3] = 1
        elif label == "t2tot2":
            i[4] = 1
        elif label == "t1tot1t2":
            i[5] = 1
        elif label == "t1tot1t1c":
            i[6] = 1
        elif label == "t1tot2t1c":
            i[7] = 1

    return out


def get_label_embed(label):
    if label == 0:
        e1 = torch.arange(32) * -9.210340371976184 / 32
        e1 = e1.exp() * label
        e1 = torch.cat([e1.cos(), e1.sin()]).unsqueeze(dim=0)
        e2 = torch.zeros(1, 256)
        e = torch.cat((e1, e2), dim=1)
    elif label == 1:
        e1 = torch.zeros(1, 64)
        e2 = torch.arange(32) * -9.210340371976184 / 32
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e3 = torch.zeros(1, 192)
        e = torch.cat((e1, e2, e3), dim=1)
    elif label == 2:
        e1 = torch.zeros(1, 128)
        e2 = torch.arange(32) * -9.210340371976184 / 32
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e3 = torch.zeros(1, 128)
        e = torch.cat((e1, e2, e3), dim=1)
    elif label == 3:
        e2 = torch.arange(64) * -9.210340371976184 / 64
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e2 = 0.5 * e2
        e3 = torch.zeros(1, 192)
        e = torch.cat((e2, e3), dim=1)
    elif label == 4:
        e1 = torch.arange(32) * -9.210340371976184 / 32
        e1 = e1.exp() * label
        e1 = torch.cat([e1.cos(), e1.sin()]).unsqueeze(dim=0)
        e1 = 0.5 * e1
        e2 = torch.zeros(1, 64)
        e3 = torch.arange(32) * -9.210340371976184 / 32
        e3 = e3.exp() * label
        e3 = torch.cat([e3.cos(), e3.sin()]).unsqueeze(dim=0)
        e3 = 0.5 * e3
        e4 = torch.zeros(1, 128)
        e = torch.cat((e1, e2, e3, e4), dim=1)
    elif label == 5:
        e1 = torch.zeros(1, 64)
        e2 = torch.arange(64) * -9.210340371976184 / 64
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e2 = 0.5 * e2
        e3 = torch.zeros(1, 128)
        e = torch.cat((e1, e2, e3), dim=1)
    return e


def get_label_embed2(label):
    if label == 0:
        e1 = torch.arange(32) * -9.210340371976184 / 32
        e1 = e1.exp() * label
        e1 = torch.cat([e1.cos(), e1.sin()]).unsqueeze(dim=0)
        e2 = torch.zeros(1, 256)
        e = torch.cat((e1, e2), dim=1)
    elif label == 1:
        e1 = torch.zeros(1, 192)
        e2 = torch.arange(32) * -9.210340371976184 / 32
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e3 = torch.zeros(1, 64)
        e = torch.cat((e1, e2, e3), dim=1)
    elif label == 2:
        e1 = torch.zeros(1, 256)
        e2 = torch.arange(32) * -9.210340371976184 / 32
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e = torch.cat((e1, e2), dim=1)
    elif label == 3:
        e1 = torch.arange(32) * -9.210340371976184 / 32
        e1 = e1.exp() * label
        e1 = torch.cat([e1.cos(), e1.sin()]).unsqueeze(dim=0)
        e1 = e1 * 0.5
        e2 = torch.zeros(1, 128)
        e3 = torch.arange(32) * -9.210340371976184 / 32
        e3 = e3.exp() * label
        e3 = torch.cat([e3.cos(), e3.sin()]).unsqueeze(dim=0)
        e3 = e3 * 0.5
        e4 = torch.zeros(1, 64)
        e = torch.cat((e1, e2, e3, e4), dim=1)
    elif label == 4:
        e1 = torch.arange(32) * -9.210340371976184 / 32
        e1 = e1.exp() * label
        e1 = torch.cat([e1.cos(), e1.sin()]).unsqueeze(dim=0)
        e1 = e1 * 0.5
        e2 = torch.zeros(1, 192)
        e3 = torch.arange(32) * -9.210340371976184 / 32
        e3 = e3.exp() * label
        e3 = torch.cat([e3.cos(), e3.sin()]).unsqueeze(dim=0)
        e3 = e3 * 0.5
        e = torch.cat((e1, e2, e3), dim=1)
    elif label == 5:
        e1 = torch.zeros(1, 192)
        e2 = torch.arange(64) * -9.210340371976184 / 64
        e2 = e2.exp() * label
        e2 = torch.cat([e2.cos(), e2.sin()]).unsqueeze(dim=0)
        e2 = e2 * 0.5
        e = torch.cat((e1, e2), dim=1)
    return e


def label2embdding(labels):
    batch_size = labels.size(0)
    out = torch.zeros(batch_size, 1, 320)
    for i, l in enumerate(labels):
        label_emb = get_label_embed(l)
        out[i] = label_emb
    return out


def label2embdding2(labels):
    batch_size = labels.size(0)
    out = torch.zeros(batch_size, 1, 320)
    for i, l in enumerate(labels):
        label_emb = get_label_embed2(l)
        out[i] = label_emb
    return out


def classification_loss(logit, target):
    return F.binary_cross_entropy_with_logits(logit, target, reduction='sum') / logit.size(0)


def gradient_penalty(y, x):
    weight = torch.ones(y.size()).cuda()
    dydx = torch.autograd.grad(outputs=y,
                               inputs=x,
                               grad_outputs=weight,
                               retain_graph=True,
                               create_graph=True,
                               only_inputs=True)[0]

    dydx = dydx.view(dydx.size(0), -1)
    dydx_l2norm = torch.sqrt(torch.sum(dydx ** 2, dim=1))
    return torch.mean((dydx_l2norm - 1) ** 2)


def seed_torch(seed=10):
    #  random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def update_lr(optim, lr):
    for param_group in optim.param_groups:
        param_group['lr'] = lr


def Find_Optimal_Cutoff(TPR, FPR, threshold):
    y = TPR - FPR
    Youden_index = np.argmax(y)  # Only the first occurrence is returned.
    optimal_threshold = threshold[Youden_index]
    point = [FPR[Youden_index], TPR[Youden_index]]
    return optimal_threshold, point


def ROC(label, slice_prob, num):
    frag = 0
    patient_label = []
    patient_prob = []
    for i in num:
        patient_label.append(label[frag])
        patient_prob.append(np.sum(slice_prob[frag:frag + i]) / i)
        frag += i
    fpr, tpr, thresholds = roc_curve(patient_label, patient_prob)
    roc_auc = auc(fpr, tpr)
    return roc_auc


def bootstrap_auc(y, pred, classes, bootstraps=100, fold_size=1000):
    statistics = np.zeros((len(classes), bootstraps))
    for c in range(len(classes)):
        df = pd.DataFrame(columns=['y', 'pred'])
        df.loc[:, 'y'] = y
        df.loc[:, 'pred'] = pred
        df_pos = df[df.y == 1]
        df_neg = df[df.y == 0]
        prevalence = len(df_pos) / len(df)
        for i in range(bootstraps):
            pos_sample = df_pos.sample(n=int(fold_size * prevalence), replace=True)
            neg_sample = df_neg.sample(n=int(fold_size * (1 - prevalence)), replace=True)
            y_sample = np.concatenate([pos_sample.y.values, neg_sample.y.values])
            pred_sample = np.concatenate([pos_sample.pred.values, neg_sample.pred.values])
            score = roc_auc_score(y_sample, pred_sample)
            statistics[c][i] = score
    return statistics


def Indicator_Calculation_val(true_label, slice_prob, num):
    # patient_prob = []
    # split = np.split(np.array(slice_prob), len(slice_prob) / 8)
    # for i in split:
    #     patient_prob.append(np.sum(i) / 8)
    #
    # fpr, tpr, thresholds = roc_curve(true_label, patient_prob)
    frag = 0
    patient_label = []
    patient_prob = []
    for i in num:
        patient_label.append(true_label[frag])
        patient_prob.append(np.sum(slice_prob[frag:frag + i]) / i)
        frag += i
    fpr, tpr, thresholds = roc_curve(patient_label, patient_prob)
    roc_auc = auc(fpr, tpr)
    optimal_th, optimal_point = Find_Optimal_Cutoff(TPR=tpr, FPR=fpr, threshold=thresholds)
    threshold = optimal_th
    pred_label = []
    for i in patient_prob:
        if i < threshold:
            pred_label.append(0)
        else:
            pred_label.append(1)
    C = confusion_matrix(patient_label, pred_label)
    TPR = C[1][1] / (C[1][0] + C[1][1])
    TNR = C[0][0] / (C[0][0] + C[0][1])
    PPV = C[1][1] / (C[1][1] + C[0][1])
    NPV = C[0][0] / (C[0][0] + C[1][0])
    ACC = (C[0][0] + C[1][1]) / (C[0][0] + C[1][1] + C[1][0] + C[0][1])

    # statistics = bootstrap_auc(true_label, patient_prob, [0, 1])
    # print('val_AUC:', round(roc_auc, 3), 'val_ACC:', round(ACC, 3), 'val_SEN:', round(TPR, 3), 'val_SPE:', round(TNR, 3), 'val_PPV:', round(PPV, 3), 'val_NPV:', round(NPV, 3))
    cm_info_val.append('val_AUC: ' + str(round(roc_auc, 3)) + ' val_ACC: ' + str(round(ACC, 3)) + ' val_SEN: ' + str(
        round(TPR, 3)) + ' val_SPE: ' + str(round(TNR, 3)) + ' val_PPV: ' + str(round(PPV, 3)) + ' val_NPV: ' + str(
        round(NPV, 3)))
    cm_info_val_np = np.array(cm_info_val)
    np.savetxt('./', cm_info_val_np, fmt='%s')
