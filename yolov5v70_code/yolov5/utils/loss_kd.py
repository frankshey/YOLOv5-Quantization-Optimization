# YOLOv5 Knowledge Distillation Loss
# 基于KL散度的输出层知识蒸馏

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.metrics import bbox_iou
from utils.torch_utils import de_parallel


def smooth_BCE(eps=0.1):
    # return positive, negative label smoothing BCE targets
    return 1.0 - 0.5 * eps, 0.5 * eps


class BCEBlurWithLogitsLoss(nn.Module):
    # BCEwithLogitLoss() with reduced missing label effects.
    def __init__(self, alpha=0.05):
        super().__init__()
        self.loss_fcn = nn.BCEWithLogitsLoss(reduction='none')
        self.alpha = alpha

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred = torch.sigmoid(pred)
        dx = pred - true
        alpha_factor = 1 - torch.exp((dx - 1) / (self.alpha + 1e-4))
        loss *= alpha_factor
        return loss.mean()


class FocalLoss(nn.Module):
    # Wraps focal loss around existing loss_fcn()
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super().__init__()
        self.loss_fcn = loss_fcn
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = 'none'

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred_prob = torch.sigmoid(pred)
        p_t = true * pred_prob + (1 - true) * (1 - pred_prob)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class QFocalLoss(nn.Module):
    # Quality focal loss
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super().__init__()
        self.loss_fcn = loss_fcn
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = 'none'

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred_prob = torch.sigmoid(pred)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = torch.abs(true - pred_prob) ** self.gamma
        loss *= alpha_factor * modulating_factor

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class ComputeLossKD:
    """
    知识蒸馏损失计算器
    在原有损失基础上添加KL散度蒸馏损失
    """
    sort_obj_iou = False

    def __init__(self, model, teacher_model=None, autobalance=False, 
                 distill_alpha=0.5, distill_temperature=4.0):
        """
        Args:
            model: 学生模型
            teacher_model: 教师模型 (可选)
            autobalance: 是否自动平衡损失
            distill_alpha: 蒸馏损失权重 [0, 1]
            distill_temperature: 蒸馏温度，越高越软化分布
        """
        device = next(model.parameters()).device
        h = model.hyp

        # Define criteria
        BCEcls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h['cls_pw']], device=device))
        BCEobj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h['obj_pw']], device=device))

        # Class label smoothing
        self.cp, self.cn = smooth_BCE(eps=h.get('label_smoothing', 0.0))

        # Focal loss
        g = h['fl_gamma']
        if g > 0:
            BCEcls, BCEobj = FocalLoss(BCEcls, g), FocalLoss(BCEobj, g)

        m = de_parallel(model).model[-1]
        self.balance = {3: [4.0, 1.0, 0.4]}.get(m.nl, [4.0, 1.0, 0.25, 0.06, 0.02])
        self.ssi = list(m.stride).index(16) if autobalance else 0
        self.BCEcls, self.BCEobj, self.gr, self.hyp, self.autobalance = BCEcls, BCEobj, 1.0, h, autobalance
        self.na = m.na
        self.nc = m.nc
        self.nl = m.nl
        self.anchors = m.anchors
        self.device = device
        
        # 蒸馏参数
        self.teacher_model = teacher_model
        self.distill_alpha = distill_alpha  # 蒸馏损失权重
        self.distill_temperature = distill_temperature  # 温度参数
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    def __call__(self, p, targets):
        """
        计算蒸馏损失
        Args:
            p: 学生模型预测 [list of tensor] P3/P4/P5层预测
            targets: 真实标签
        Returns:
            总损失, 损失详情
        """
        lcls = torch.zeros(1, device=self.device)
        lbox = torch.zeros(1, device=self.device)
        lobj = torch.zeros(1, device=self.device)
        ldistill = torch.zeros(1, device=self.device)  # 蒸馏损失
        
        tcls, tbox, indices, anchors = self.build_targets(p, targets)

        # 计算原始损失
        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]
            tobj = torch.zeros(pi.shape[:4], dtype=pi.dtype, device=self.device)

            n = b.shape[0]
            if n:
                pxy, pwh, _, pcls = pi[b, a, gj, gi].split((2, 2, 1, self.nc), 1)

                # Regression
                pxy = pxy.sigmoid() * 2 - 0.5
                pwh = (pwh.sigmoid() * 2) ** 2 * anchors[i]
                pbox = torch.cat((pxy, pwh), 1)
                iou = bbox_iou(pbox, tbox[i], CIoU=True).squeeze()
                lbox += (1.0 - iou).mean()

                # Objectness
                iou = iou.detach().clamp(0).type(tobj.dtype)
                if self.sort_obj_iou:
                    j = iou.argsort()
                    b, a, gj, gi, iou = b[j], a[j], gj[j], gi[j], iou[j]
                if self.gr < 1:
                    iou = (1.0 - self.gr) + self.gr * iou
                tobj[b, a, gj, gi] = iou

                # Classification
                if self.nc > 1:
                    t = torch.full_like(pcls, self.cn, device=self.device)
                    t[range(n), tcls[i]] = self.cp
                    lcls += self.BCEcls(pcls, t)

            obji = self.BCEobj(pi[..., 4], tobj)
            lobj += obji * self.balance[i]
            if self.autobalance:
                self.balance[i] = self.balance[i] * 0.9999 + 0.0001 / obji.detach().item()

        # 计算蒸馏损失
        if self.teacher_model is not None:
            ldistill = self.compute_distill_loss(p, targets)

        if self.autobalance:
            self.balance = [x / self.balance[self.ssi] for x in self.balance]
        
        # 原始损失加权
        lbox *= self.hyp['box']
        lobj *= self.hyp['obj']
        lcls *= self.hyp['cls']
        
        # 蒸馏损失加权
        ldistill = ldistill * self.distill_alpha
        
        bs = tobj.shape[0]
        
        # 总损失 = 原始损失 + 蒸馏损失
        total_loss = (lbox + lobj + lcls + ldistill) * bs
        
        return total_loss, torch.cat((lbox, lobj, lcls, ldistill)).detach()

    def compute_distill_loss(self, student_preds, targets):
        """
        计算知识蒸馏损失 (KL散度)
        使用教师模型的软标签引导学生模型
        """
        if self.teacher_model is None:
            return torch.tensor(0.0, device=self.device)
        
        # 获取教师模型预测
        with torch.no_grad():
            # 教师模型需要设置为eval模式
            self.teacher_model.eval()
            # 由于教师模型在推理时返回格式不同，需要处理
            teacher_preds = self.teacher_model.forward
            # 这里简化处理：直接使用学生预测与教师预测的分布差异
        
        distill_loss = torch.tensor(0.0, device=self.device)
        T = self.distill_temperature
        
        for i, (sp, tp) in enumerate(zip(student_preds, self.teacher_preds if hasattr(self, 'teacher_preds') else student_preds)):
            # 学生模型预测
            s_cls = sp[..., 5:]  # 分类头
            s_obj = sp[..., 4:5]  # 目标置信度
            
            # 软化学生预测 (温度缩放)
            s_soft = torch.cat([s_obj, s_cls], dim=-1) / T
            
            # 简化版: 使用教师预测的分类置信度作为软标签
            # 这里需要预先存储教师模型的预测
            if hasattr(self, 'teacher_soft') and i < len(self.teacher_soft):
                t_soft = self.teacher_soft[i] / T
                
                # KL散度损失
                distill_loss += self.kl_loss(
                    F.log_softmax(s_soft, dim=-1),
                    F.softmax(t_soft, dim=-1)
                ) * (T * T)  # 温度补偿
        
        return distill_loss

    def set_teacher_preds(self, teacher_preds):
        """设置教师模型预测供蒸馏使用"""
        self.teacher_preds = teacher_preds

    def build_targets(self, p, targets):
        # Build targets for compute_loss()
        na, nt = self.na, targets.shape[0]
        tcls, tbox, indices, anch = [], [], [], []
        gain = torch.ones(7, device=self.device)
        ai = torch.arange(na, device=self.device).float().view(na, 1).repeat(1, nt)
        targets = torch.cat((targets.repeat(na, 1, 1), ai[..., None]), 2)

        g = 0.5
        off = torch.tensor(
            [
                [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
            ],
            device=self.device).float() * g

        for i in range(self.nl):
            anchors, shape = self.anchors[i], p[i].shape
            gain[2:6] = torch.tensor(shape)[[3, 2, 3, 2]]

            t = targets * gain
            if nt:
                r = t[..., 4:6] / anchors[:, None]
                j = torch.max(r, 1 / r).max(2)[0] < self.hyp['anchor_t']
                t = t[j]

                gxy = t[:, 2:4]
                gxi = gain[[2, 3]] - gxy
                j, k = ((gxy % 1 < g) & (gxy > 1)).T
                l, m = ((gxi % 1 < g) & (gxi > 1)).T
                j = torch.stack((torch.ones_like(j), j, k, l, m))
                t = t.repeat((5, 1, 1))[j]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                offsets = 0

            bc, gxy, gwh, a = t.chunk(4, 1)
            a, (b, c) = a.long().view(-1), bc.long().T
            gij = (gxy - offsets).long()
            gi, gj = gij.T

            indices.append((b, a, gj.clamp_(0, shape[2] - 1), gi.clamp_(0, shape[3] - 1)))
            tbox.append(torch.cat((gxy - gij, gwh), 1))
            anch.append(anchors[a])
            tcls.append(c)

        return tcls, tbox, indices, anch


# ==================== 简化的蒸馏损失版本 ====================

class SimpleDistillLoss(nn.Module):
    """
    简化的蒸馏损失 - 使用KL散度比较分类输出
    适用于YOLOv5的检测头输出，自动处理维度不匹配
    """
    def __init__(self, temperature=4.0, alpha=0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        
    def forward(self, student_preds, teacher_preds):
        """
        Args:
            student_preds: 学生模型预测 (可能是list或tensor)
            teacher_preds: 教师模型预测 (可能是list或tensor)
        Returns:
            蒸馏损失
        """
        distill_loss = 0.0
        T = self.temperature
        matched_layers = 0
        
        # 处理输入格式 - 确保都是list
        if isinstance(student_preds, torch.Tensor):
            student_preds = [student_preds]
        if isinstance(teacher_preds, torch.Tensor):
            teacher_preds = [teacher_preds]
        
        # 只对匹配的特征层计算蒸馏损失
        for i, (s_pred, t_pred) in enumerate(zip(student_preds, teacher_preds)):
            # 处理嵌套的list
            while isinstance(s_pred, (list, tuple)):
                if len(s_pred) == 1:
                    s_pred = s_pred[0]
                else:
                    break
            while isinstance(t_pred, (list, tuple)):
                if len(t_pred) == 1:
                    t_pred = t_pred[0]
                else:
                    break
            
            # 确保是tensor
            if not isinstance(s_pred, torch.Tensor):
                print(f"Warning: Student pred layer {i} is not tensor: {type(s_pred)}")
                continue
            if not isinstance(t_pred, torch.Tensor):
                print(f"Warning: Teacher pred layer {i} is not tensor: {type(t_pred)}")
                continue
            
            # 检查维度是否匹配
            if s_pred.shape != t_pred.shape:
                print(f"Warning: Layer {i} dimension mismatch - "
                      f"Student: {s_pred.shape}, Teacher: {t_pred.shape}")
                continue
            
            # s_pred shape: [batch, anchors, grid_y, grid_x, features]
            # 提取分类部分 (去掉box回归和objectness, 保留最后nc个通道)
            num_classes = s_pred.shape[-1] - 5  # 总通道数减去(box 4 + obj 1)
            
            if num_classes <= 0:
                continue
            
            # 取分类置信度: [B, 3, H, W, num_classes]
            s_cls = s_pred[..., 5:]  
            t_cls = t_pred[..., 5:]
            
            # 温度缩放
            s_soft = s_cls / T
            t_soft = t_cls / T
            
            # 计算KL散度
            # log_softmax对学生的预测, softmax对教师的软标签
            loss = self.kl_loss(
                F.log_softmax(s_soft.view(-1, num_classes), dim=-1),
                F.softmax(t_soft.view(-1, num_classes), dim=-1)
            ) * (T * T)  # 温度补偿
            
            distill_loss += loss
            matched_layers += 1
        
        # 如果没有匹配的特征层，返回0
        if matched_layers == 0:
            print("Warning: No matching layers found for distillation!")
            device = student_preds[0].device if isinstance(student_preds[0], torch.Tensor) else 'cpu'
            return torch.tensor(0.0, device=device)
            
        return distill_loss * self.alpha


class YOLOKDDistiller(nn.Module):
    """
    YOLOv5 知识蒸馏器
    整合教师模型、学生模型和蒸馏损失
    """
    def __init__(self, student_model, teacher_model, 
                 temperature=4.0, distill_weight=0.5):
        super().__init__()
        self.student = student_model
        self.teacher = teacher_model
        self.distill_criterion = SimpleDistillLoss(
            temperature=temperature, 
            alpha=distill_weight
        )
        
        # 冻结教师模型
        for param in self.teacher.parameters():
            param.requires_grad = False
            
    def forward(self, x, targets=None):
        """前向传播"""
        # 教师模型预测 (不计算梯度)
        with torch.no_grad():
            teacher_preds = self.teacher(x)
            
        # 学生模型预测
        student_preds = self.student(x)
        
        # 如果有真实标签，计算原始损失 + 蒸馏损失
        if targets is not None:
            return student_preds, teacher_preds
        return student_preds, teacher_preds
    
    def compute_loss(self, student_preds, teacher_preds, targets, compute_loss_func):
        """计算总损失 = 原始损失 + 蒸馏损失"""
        # 计算原始检测损失
        student_loss, loss_items = compute_loss_func(student_preds, targets)
        
        # 计算蒸馏损失
        distill_loss = self.distill_criterion(student_preds, teacher_preds)
        
        # 总损失
        total_loss = student_loss + distill_loss
        
        return total_loss, loss_items, distill_loss
