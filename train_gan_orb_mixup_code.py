import torch
import numpy as np
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter
from dataset_orb import Dataset_gan, Dataset_gan_test
from model import netD, define_G1, define_G2, MLP1, MLP2
from utils import label2onehot, classification_loss, gradient_penalty, seed_torch, update_lr, label2embdding, ROC, \
    label2embdding2, Indicator_Calculation_test, Indicator_Calculation_val

import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.use('Agg')


def trian_gan():
    seed_torch(10)
    EPOCH = 500
    batch_size = 4

    # Load test set images for sampling examples
    test_data = Dataset_gan('./')
    fix_loader = data.DataLoader(dataset=test_data, batch_size=1, num_workers=0)
    fix_iter = iter(fix_loader)
    for i in range(20):
        next(fix_iter)
    t1_fix_1, t1ce_fix_1, t2_fix_1, t1t2_fix_1, t1t1c_fix_1, t2t1c_fix_1, _ = next(fix_iter)
    for i in range(15):
        next(fix_iter)
    t1_fix_2, t1ce_fix_2, t2_fix_2, t1t2_fix_2, t1t1c_fix_2, t2t1c_fix_2, _ = next(fix_iter)
    for i in range(25):
        next(fix_iter)
    t1_fix_3, t1ce_fix_3, t2_fix_3, t1t2_fix_3, t1t1c_fix_3, t2t1c_fix_3, _ = next(fix_iter)
    del fix_loader, fix_iter, test_data

    # Load training and validation data
    train_data = Dataset_gan('./')
    train_loader = data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    train_label = np.load('./')
    train_num = np.load('./')

    val_data = Dataset_gan('./')
    val_loader = data.DataLoader(dataset=val_data, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    val_label = np.load('./')
    val_num = np.load('./')

    # Instantiate generator, discriminator, and classifier, and load pre-trained weights for GAN
    generator1 = define_G1(norm='instance')
    generator2 = define_G2(norm='instance')
    discriminator1 = netD(c_dim=6)
    discriminator2 = netD(c_dim=6)
    classifier1 = MLP1(1536, 2)
    classifier2 = MLP2(512, 2)

    optimizer_g1 = torch.optim.Adam(generator1.parameters(), lr=0.001)
    optimizer_g2 = torch.optim.Adam(generator2.parameters(), lr=0.001)
    optimizer_d1 = torch.optim.Adam(discriminator1.parameters(), lr=0.001)
    optimizer_d2 = torch.optim.Adam(discriminator2.parameters(), lr=0.001)
    optimizer_c = torch.optim.Adam(classifier1.parameters(), lr=0.0001)

    generator1.cuda()
    generator2.cuda()
    discriminator1.cuda()
    discriminator2.cuda()
    classifier1.cuda()
    classifier2.cuda()

    # generator.load_state_dict(torch.load(".pth"))
    # discriminator.load_state_dict(torch.load(".pth"))

    LAMBDA_REC = 0.1
    LAMBDA_CLS = 10
    LAMBDA_CLF = 50
    LAMBDA_GP = 100

    train_auc = []
    train_loss = []
    val_auc = []
    val_loss = []
    writer = SummaryWriter(log_dir='./')
    cost = torch.nn.CrossEntropyLoss()

    num_iter_val = len(val_loader)
    num_iter_train = len(train_loader)
    threshold_save_val = 0.85

    for epoch in range(EPOCH):
        if epoch >= 100:
            decay_factor = (EPOCH - epoch) / (EPOCH - 100)
            lr_g = 0.001 * decay_factor
            lr_d = 0.001 * decay_factor
            lr_c = 0.0001 * decay_factor

            # 更新学习率
            update_lr(optimizer_g1, lr_g)
            update_lr(optimizer_g2, lr_g)
            update_lr(optimizer_d1, lr_d)
            update_lr(optimizer_d2, lr_d)
            update_lr(optimizer_c, lr_c)
            print('change lr to :', optimizer_g1.param_groups[0]['lr'])

        # Initialize loss value
        d_loss_1, d_loss_2 = 0, 0
        g_loss_1, g_loss_2 = 0, 0
        d_loss_real_1, d_loss_real_2 = 0, 0
        d_loss_cls_1, d_loss_cls_2 = 0, 0
        d_loss_fake_1, d_loss_fake_2 = 0, 0
        d_loss_gp_1, d_loss_gp_2 = 0, 0
        g_loss_fake_1, g_loss_fake_2 = 0, 0
        g_loss_cls_1, g_loss_cls_2 = 0, 0
        g_loss_rec_1, g_loss_rec_2 = 0, 0
        g_loss_clf_ = 0
        c_loss_train_ = 0
        c_loss_val_ = 0

        train_prob_slice = []
        val_prob_slice = []

        discriminator1.train()
        discriminator2.train()
        generator1.train()
        generator2.train()
        classifier1.train()
        classifier2.train()

        for i, (t1, t1ce, t2, t1t2, t2t1c, t1t1c, label) in enumerate(train_loader):
            # Convert tags into codes and provide channels
            ch_label = torch.randint(6, (t1.size(0),))
            ch_label_eb = label2embdding(ch_label).cuda()
            sorce = torch.zeros(t1.size(0), t1.size(1), t1.size(2), t1.size(3))
            target = torch.zeros(t1.size(0), t1.size(1), t1.size(2), t1.size(3))
            for i, l in enumerate(ch_label):
                if l == 0:
                    sorce[i] = t1[i]
                    target[i] = t1[i]
                elif l == 1:
                    sorce[i] = t1[i]
                    target[i] = t2[i]
                elif l == 2:
                    sorce[i] = t1[i]
                    target[i] = t1ce[i]
                elif l == 3:
                    sorce[i] = t1[i]
                    target[i] = t1t2[i]
                elif l == 4:
                    sorce[i] = t1[i]
                    target[i] = t1t1c[i]
                elif l == 5:
                    sorce[i] = t1[i]
                    target[i] = t2t1c[i]
                else:
                    print('error!!!')
            ############################### discriminator1 ################################
            out_src, out_cls = discriminator1(target.float().cuda(), sorce.float().cuda())
            d_loss_real1 = - torch.mean(out_src.sum([1, 2, 3]))
            d_loss_cls1 = classification_loss(out_cls, label2onehot(ch_label, dim=6).cuda())

            _, fake = generator1(sorce.float().cuda(), ch_label_eb)
            out_src, out_cls = discriminator1(fake.detach(), sorce.float().cuda())
            d_loss_fake1 = torch.mean(out_src.sum([1, 2, 3]))

            alpha = torch.rand(target.size(0), 1, 1, 1).cuda()
            x_hat = (alpha * target.cuda().data + (1 - alpha) * fake.data).requires_grad_(True)
            out_src, _ = discriminator1(x_hat, sorce.float().cuda())
            d_loss_gp1 = gradient_penalty(out_src, x_hat)

            d_loss1 = d_loss_real1 + d_loss_fake1 + LAMBDA_CLS * d_loss_cls1 + LAMBDA_GP * d_loss_gp1
            optimizer_d1.zero_grad()
            d_loss1.backward()
            optimizer_d1.step()

            ############################### generator1 ################################
            _, fake = generator1(sorce.float().cuda(), ch_label_eb)
            out_src, out_cls = discriminator1(fake, sorce.float().cuda())
            g_loss_fake1 = -torch.mean(out_src.sum([1, 2, 3]))
            g_loss_cls1 = classification_loss(out_cls, label2onehot(ch_label, dim=6).cuda())

            g_loss_rec1 = torch.mean(torch.abs(target.float().cuda() - fake).sum([1, 2, 3]))

            g_loss1 = g_loss_fake1 + LAMBDA_CLS * g_loss_cls1 + g_loss_rec1 * LAMBDA_REC
            optimizer_g1.zero_grad()
            g_loss1.backward()
            optimizer_g1.step()

            ############################### Self representation module ################################
            ch_label1 = torch.randint(6, (t1.size(0),))
            ch_label_eb1 = label2embdding2(ch_label1).cuda()
            sorce = torch.zeros(t1.size(0), t1.size(1), t1.size(2), t1.size(3))
            target = torch.zeros(t1.size(0), t1.size(1), t1.size(2), t1.size(3))
            for i, l in enumerate(ch_label1):
                if l == 0:
                    sorce[i] = t1[i]
                    target[i] = t1[i]
                elif l == 1:
                    sorce[i] = t2[i]
                    target[i] = t2[i]
                elif l == 2:
                    sorce[i] = t1ce[i]
                    target[i] = t1ce[i]
                elif l == 3:
                    sorce[i] = t1t2[i]
                    target[i] = t1t2[i]
                elif l == 4:
                    sorce[i] = t1t1c[i]
                    target[i] = t1t1c[i]
                elif l == 5:
                    sorce[i] = t2t1c[i]
                    target[i] = t2t1c[i]
                else:
                    print('error!!!')

            ############################### discriminator2 ################################
            out_src, out_cls = discriminator2(target.float().cuda(), sorce.float().cuda())
            d_loss_real2 = - torch.mean(out_src.sum([1, 2, 3]))
            d_loss_cls2 = classification_loss(out_cls, label2onehot(ch_label1, dim=6).cuda())

            _, fake = generator2(sorce.float().cuda(), ch_label_eb1)
            out_src, out_cls = discriminator2(fake.detach(), sorce.float().cuda())
            d_loss_fake2 = torch.mean(out_src.sum([1, 2, 3]))

            alpha = torch.rand(target.size(0), 1, 1, 1).cuda()
            x_hat = (alpha * target.cuda().data + (1 - alpha) * fake.data).requires_grad_(True)
            out_src, _ = discriminator2(x_hat, sorce.float().cuda())
            d_loss_gp2 = gradient_penalty(out_src, x_hat)

            d_loss2 = d_loss_real2 + d_loss_fake2 + LAMBDA_CLS * d_loss_cls2 + LAMBDA_GP * d_loss_gp2
            optimizer_d2.zero_grad()
            d_loss2.backward()
            optimizer_d2.step()

            ############################### generator2 ################################
            _, fake = generator2(sorce.float().cuda(), ch_label_eb1)
            out_src, out_cls = discriminator2(fake, sorce.float().cuda())
            g_loss_fake2 = -torch.mean(out_src.sum([1, 2, 3]))
            g_loss_cls2 = classification_loss(out_cls, label2onehot(ch_label1, dim=6).cuda())

            g_loss_rec2 = torch.mean(torch.abs(target.float().cuda() - fake).sum([1, 2, 3]))

            _, fake_img = generator1(t1.float().cuda(), ch_label_eb)
            fake_ft, _ = generator2(fake_img, ch_label_eb1)
            fake_ft = torch.squeeze(torch.squeeze(fake_ft, dim=3), dim=2).cuda()

            predict = classifier2(fake_ft)

            g_loss_clf = cost(predict, label.squeeze(dim=1).long().cuda())

            g_loss2 = g_loss_fake2 + LAMBDA_CLS * g_loss_cls2 + g_loss_rec2 * LAMBDA_REC + g_loss_clf * LAMBDA_CLF
            optimizer_g2.zero_grad()
            g_loss2.backward()
            optimizer_g2.step()

            ############################### classifier ################################
            _, t2_fake_img = generator1(t1.float().cuda(), label2embdding(torch.ones([t1.size(0)]) * 1).cuda())
            _, t1ce_fake_img = generator1(t1.float().cuda(), label2embdding(torch.ones([t1.size(0)]) * 2).cuda())

            t1_real_ft, _ = generator2(t1.float().cuda(), label2embdding2(torch.ones([t1.size(0)]) * 0).cuda())
            t2_fake_ft, _ = generator2(t2_fake_img, label2embdding2(torch.ones([t1.size(0)]) * 1).cuda())
            t1ce_fake_ft, _ = generator2(t1ce_fake_img, label2embdding2(torch.ones([t1.size(0)]) * 2).cuda())

            t1_real_ft = torch.squeeze(torch.squeeze(t1_real_ft, dim=3), dim=2).cuda()
            t1ce_fake_ft = torch.squeeze(torch.squeeze(t1ce_fake_ft, dim=3), dim=2).cuda()
            t2_fake_ft = torch.squeeze(torch.squeeze(t2_fake_ft, dim=3), dim=2).cuda()

            predict = classifier1(torch.cat([t1_real_ft, t1ce_fake_ft, t2_fake_ft], dim=1).detach())
            c_loss_train = cost(predict, label.squeeze(dim=1).long().cuda())
            optimizer_c.zero_grad()
            c_loss_train.backward()
            optimizer_c.step()

            _, id_ = torch.max(predict.data, 1)
            for i in id_:
                train_prob_slice.append(i.data.cpu().numpy())

            d_loss_1 += d_loss1.data.cpu().numpy()
            d_loss_2 += d_loss2.data.cpu().numpy()
            g_loss_1 += g_loss1.data.cpu().numpy()
            g_loss_2 += g_loss2.data.cpu().numpy()
            c_loss_train_ += c_loss_train.data.cpu().numpy()
            d_loss_real_1 += d_loss_real1.data.cpu().numpy()
            d_loss_real_2 += d_loss_real2.data.cpu().numpy()
            d_loss_cls_1 += d_loss_cls1.data.cpu().numpy()
            d_loss_cls_2 += d_loss_cls2.data.cpu().numpy()
            d_loss_fake_1 += d_loss_fake1.data.cpu().numpy()
            d_loss_fake_2 += d_loss_fake2.data.cpu().numpy()
            d_loss_gp_1 += d_loss_gp1.data.cpu().numpy()
            d_loss_gp_2 += d_loss_gp2.data.cpu().numpy()
            g_loss_fake_1 += g_loss_fake1.data.cpu().numpy()
            g_loss_fake_2 += g_loss_fake2.data.cpu().numpy()
            g_loss_cls_1 += g_loss_cls1.data.cpu().numpy()
            g_loss_cls_2 += g_loss_cls2.data.cpu().numpy()
            g_loss_rec_1 += g_loss_rec1.data.cpu().numpy()
            g_loss_rec_2 += g_loss_rec2.data.cpu().numpy()
            g_loss_clf_ += g_loss_clf.data.cpu().numpy()

        generator1.eval()
        generator2.eval()
        discriminator1.eval()
        discriminator2.eval()
        classifier1.eval()
        classifier2.eval()

        # Verification process for each batch
        for i, (t1, t1ce, t2, t1t2, t1t1c, t2t1c, label) in enumerate(val_loader):
            _, t2_fake_img = generator1(t1.float().cuda(), label2embdding(torch.ones([t1.size(0)]) * 1).cuda())
            _, t1ce_fake_img = generator1(t1.float().cuda(), label2embdding(torch.ones([t1.size(0)]) * 2).cuda())

            t1_real_ft, _ = generator2(t1.float().cuda(), label2embdding2(torch.ones([t1.size(0)]) * 0).cuda())
            t2_fake_ft, _ = generator2(t2_fake_img, label2embdding2(torch.ones([t1.size(0)]) * 1).cuda())
            t1ce_fake_ft, _ = generator2(t1ce_fake_img, label2embdding2(torch.ones([t1.size(0)]) * 2).cuda())

            t1_real_ft = torch.squeeze(torch.squeeze(t1_real_ft, dim=3), dim=2).cuda()
            t1ce_fake_ft = torch.squeeze(torch.squeeze(t1ce_fake_ft, dim=3), dim=2).cuda()
            t2_fake_ft = torch.squeeze(torch.squeeze(t2_fake_ft, dim=3), dim=2).cuda()

            predict = classifier1(torch.cat([t1_real_ft, t1ce_fake_ft, t2_fake_ft], dim=1))
            c_loss_val = cost(predict, label.squeeze(dim=1).long().cuda())

            _, id_ = torch.max(predict.data, 1)
            for i in id_:
                val_prob_slice.append(i.data.cpu().numpy())

            c_loss_val_ += c_loss_val.data.cpu().numpy()

        Indicator_Calculation_val(val_label, val_prob_slice, val_num)
        # Printing loss
        print(
            'EPOCH %d : d_loss_1 = %.4f , g_loss_1 = %.4f , c_loss_train = %.4f, c_auc_train = %.4f, c_loss_val = %.4f, c_auc_val = %.4f' % (
                epoch, d_loss_1 / num_iter_train, g_loss_1 / num_iter_train, c_loss_train_ / num_iter_train,
                ROC(train_label, train_prob_slice, train_num), c_loss_val_ / num_iter_val,
                ROC(val_label, val_prob_slice, val_num)))
        print(
            " d_real_1 = %.4f , d_fake_1 = %.4f , d_cls_1 = %.4f , d_gp_1 = %.4f |  g_fake_1 = %.4f , g_cls_1 = %.4f , g_rec_1 = %.4f , g_clf = %.4f" % (
                d_loss_real_1 / num_iter_train, d_loss_fake_1 / num_iter_train, d_loss_cls_1 / num_iter_train,
                d_loss_gp_1,
                g_loss_fake_1 / num_iter_train, g_loss_cls_1 / num_iter_train, g_loss_rec_1 / num_iter_train,
                g_loss_clf_ / num_iter_train))

        writer.add_scalar(tag="Discriminator/d_loss_1", scalar_value=d_loss_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_2", scalar_value=d_loss_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_real_1", scalar_value=d_loss_real_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_real_2", scalar_value=d_loss_real_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_fake_1", scalar_value=d_loss_fake_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_fake_2", scalar_value=d_loss_fake_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_cls_1", scalar_value=d_loss_cls_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_cls_2", scalar_value=d_loss_cls_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_gp_1", scalar_value=d_loss_gp_1, global_step=epoch)
        writer.add_scalar(tag="Discriminator/d_loss_gp_2", scalar_value=d_loss_gp_2, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_1", scalar_value=g_loss_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_2", scalar_value=g_loss_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_fake_1", scalar_value=g_loss_fake_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_fake_2", scalar_value=g_loss_fake_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_cls_1", scalar_value=g_loss_cls_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_cls_2", scalar_value=g_loss_cls_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_rec_1", scalar_value=g_loss_rec_1 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_rec_2", scalar_value=g_loss_rec_2 / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Generator/g_loss_clf", scalar_value=g_loss_clf_ / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Classifier/c_loss_train", scalar_value=c_loss_train_ / num_iter_train, global_step=epoch)
        writer.add_scalar(tag="Classifier/c_auc", scalar_value=ROC(train_label, train_prob_slice, train_num), global_step=epoch)

        train_loss.append(c_loss_train_ / num_iter_train)
        train_auc.append(ROC(train_label, train_prob_slice, train_num))
        val_loss.append(c_loss_val_ / num_iter_val)
        val_auc.append(ROC(val_label, val_prob_slice, val_num))
        x = [i for i in range(epoch + 1)]

        plt.figure()
        plt.plot(x, train_loss, label='train_loss')
        plt.plot(x, val_loss, label='val_loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('./', format='png')
        plt.close()

        plt.figure()
        plt.plot(x, train_auc, label='train_auc')
        plt.plot(x, val_auc, label='val_auc')
        plt.legend()
        plt.grid(True)
        plt.savefig('./', format='png')
        plt.close()

        generator1.eval()
        c_fix = label2embdding(torch.tensor([1])).float().cuda()
        fix_1_1 = generator1(t1_fix_1.float().cuda(), c_fix)[1].data.cpu().numpy()
        fix_1_2 = generator1(t1_fix_2.float().cuda(), c_fix)[1].data.cpu().numpy()
        fix_1_3 = generator1(t1_fix_3.float().cuda(), c_fix)[1].data.cpu().numpy()
        c_fix = label2embdding(torch.tensor([2])).float().cuda()
        fix_2_1 = generator1(t1_fix_1.float().cuda(), c_fix)[1].data.cpu().numpy()
        fix_2_2 = generator1(t1_fix_2.float().cuda(), c_fix)[1].data.cpu().numpy()
        fix_2_3 = generator1(t1_fix_3.float().cuda(), c_fix)[1].data.cpu().numpy()

        gen_fix_1 = np.hstack((t1_fix_1[0][0] * 255, fix_1_1[0][0] * 255, fix_2_1[0][0] * 255, t2_fix_1[0][0] * 255, t1ce_fix_1[0][0] * 255))
        gen_fix_2 = np.hstack((t1_fix_2[0][0] * 255, fix_1_2[0][0] * 255, fix_2_2[0][0] * 255, t2_fix_2[0][0] * 255, t1ce_fix_2[0][0] * 255))
        gen_fix_3 = np.hstack((t1_fix_3[0][0] * 255, fix_1_3[0][0] * 255, fix_2_3[0][0] * 255, t2_fix_3[0][0] * 255, t1ce_fix_3[0][0] * 255))
        fix_all = np.vstack((gen_fix_1, gen_fix_2, gen_fix_3))

        if (epoch + 1) % 10 == 0:
            plt.axis('off')
            plt.imsave('./' + str(epoch + 1) + ".png", fix_all, cmap='gray')
            plt.close()

        # Save model weights
        if val_auc[epoch] >= threshold_save_val:
            threshold_save_val = val_auc[epoch]
            model_save_g1 = './' + str(epoch) + '_val_best.pth'
            model_save_d1 = './' + str(epoch) + '_val_best.pth'
            model_save_g2 = './' + str(epoch) + '_val_best.pth'
            model_save_d2 = './' + str(epoch) + '_val_best.pth'
            model_save_c1 = './' + str(epoch) + '_val_best.pth'
            model_save_c2 = './' + str(epoch) + '_val_best.pth'
            torch.save(generator1.state_dict(), model_save_g1)
            torch.save(discriminator1.state_dict(), model_save_d1)
            torch.save(generator2.state_dict(), model_save_g2)
            torch.save(discriminator2.state_dict(), model_save_d2)
            torch.save(classifier1.state_dict(), model_save_c1)
            torch.save(classifier2.state_dict(), model_save_c2)


if __name__ == '__main__':
    trian_gan()
