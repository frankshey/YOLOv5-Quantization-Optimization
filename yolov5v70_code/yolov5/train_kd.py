# YOLOv5 Knowledge Distillation Training Script
# 知识蒸馏训练脚本

import argparse
import math
import os
import random
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

import val as validate
from models.experimental import attempt_load
from models.yolo import Model
from utils.autoanchor import check_anchors
from utils.autobatch import check_train_batch_size
from utils.callbacks import Callbacks
from utils.dataloaders import create_dataloader
from utils.downloads import attempt_download, is_url
from utils.general import (LOGGER, TQDM_BAR_FORMAT, check_amp, check_dataset, check_file, check_git_info,
                         check_git_status, check_img_size, check_requirements, check_suffix, check_yaml, colorstr,
                         get_latest_run, increment_path, init_seeds, intersect_dicts, labels_to_class_weights,
                         labels_to_image_weights, methods, one_cycle, print_args, print_mutation, strip_optimizer,
                         yaml_save)
from utils.loggers import Loggers
from utils.loggers.comet.comet_utils import check_comet_resume
from utils.loss import ComputeLoss
from utils.loss_kd import SimpleDistillLoss, YOLOKDDistiller
from utils.metrics import fitness
from utils.plots import plot_evolve
from utils.torch_utils import (EarlyStopping, ModelEMA, de_parallel, select_device, smart_DDP, smart_optimizer,
                              smart_resume, torch_distributed_zero_first)

LOCAL_RANK = int(os.getenv('LOCAL_RANK', -1))
RANK = int(os.getenv('RANK', -1))
WORLD_SIZE = int(os.getenv('WORLD_SIZE', 1))
GIT_INFO = check_git_info()


def train_kd(hyp, opt, device, callbacks):
    save_dir, epochs, batch_size, weights, single_cls, evolve, data, cfg, resume, noval, nosave, workers, freeze = \
        Path(opt.save_dir), opt.epochs, opt.batch_size, opt.weights, opt.single_cls, opt.evolve, opt.data, opt.cfg, \
        opt.resume, opt.noval, opt.nosave, opt.workers, opt.freeze
    
    teacher_weights = opt.teacher_weights
    distill_alpha = opt.distill_alpha
    distill_temperature = opt.distill_temperature
    
    callbacks.run('on_pretrain_routine_start')

    w = save_dir / 'weights'
    (w.parent if evolve else w).mkdir(parents=True, exist_ok=True)
    last, best = w / 'last.pt', w / 'best.pt'

    if isinstance(hyp, str):
        with open(hyp, errors='ignore') as f:
            hyp = yaml.safe_load(f)
    LOGGER.info(colorstr('hyperparameters: ') + ', '.join(f'{k}={v}' for k, v in hyp.items()))
    opt.hyp = hyp.copy()

    if not evolve:
        yaml_save(save_dir / 'hyp.yaml', hyp)
        yaml_save(save_dir / 'opt.yaml', vars(opt))

    data_dict = None
    if RANK in {-1, 0}:
        loggers = Loggers(save_dir, weights, opt, hyp, LOGGER)
        for k in methods(loggers):
            callbacks.register_action(k, callback=getattr(loggers, k))
        data_dict = loggers.remote_dataset
        if resume:
            weights, epochs, hyp, batch_size = opt.weights, opt.epochs, opt.hyp, opt.batch_size

    plots = not evolve and not opt.noplots
    cuda = device.type != 'cpu'
    init_seeds(opt.seed + 1 + RANK, deterministic=True)
    with torch_distributed_zero_first(LOCAL_RANK):
        data_dict = data_dict or check_dataset(data)
    train_path, val_path = data_dict['train'], data_dict['val']
    nc = 1 if single_cls else int(data_dict['nc'])
    names = {0: 'item'} if single_cls and len(data_dict['names']) != 1 else data_dict['names']
    is_coco = isinstance(val_path, str) and val_path.endswith('coco/val2017.txt')

    # 加载学生模型
    check_suffix(weights, '.pt')
    pretrained = weights.endswith('.pt')
    if pretrained:
        with torch_distributed_zero_first(LOCAL_RANK):
            weights = attempt_download(weights)
        ckpt = torch.load(weights, map_location='cpu', weights_only=False)
        model = Model(cfg or ckpt['model'].yaml, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)
        exclude = ['anchor'] if (cfg or hyp.get('anchors')) and not resume else []
        csd = ckpt['model'].float().state_dict()
        csd = intersect_dicts(csd, model.state_dict(), exclude=exclude)
        model.load_state_dict(csd, strict=False)
        LOGGER.info(f'Student model loaded: {len(csd)}/{len(model.state_dict())} items transferred')
    else:
        model = Model(cfg, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)
    
    # 加载教师模型
    LOGGER.info(f'Loading teacher model: {teacher_weights}')
    teacher_ckpt = torch.load(attempt_download(teacher_weights), map_location='cpu', weights_only=False)
    teacher_cfg = teacher_ckpt['model'].yaml if 'model' in teacher_ckpt else 'models/yolov5m.yaml'
    
    if isinstance(teacher_cfg, dict):
        teacher_yaml = teacher_cfg
    else:
        with open(teacher_cfg if os.path.exists(teacher_cfg) else 'models/yolov5m.yaml', errors='ignore') as f:
            teacher_yaml = yaml.safe_load(f)
    
    if teacher_yaml.get('nc', 80) != nc:
        LOGGER.info(f'Overriding teacher nc={teacher_yaml.get("nc")} -> nc={nc}')
        teacher_yaml['nc'] = nc
    
    teacher_model = Model(teacher_yaml if isinstance(teacher_yaml, dict) else teacher_cfg, ch=3, nc=nc).to(device)
    
    if 'model' in teacher_ckpt:
        teacher_model.load_state_dict(teacher_ckpt['model'].float().state_dict(), strict=True)
    
    # 冻结教师模型
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()
    LOGGER.info(f'Teacher model loaded and frozen')

    freeze = [f'model.{x}.' for x in (freeze if len(freeze) > 1 else range(freeze[0]))]
    for k, v in model.named_parameters():
        v.requires_grad = True
        if any(x in k for x in freeze):
            v.requires_grad = False

    gs = max(int(model.stride.max()), 32)
    imgsz = check_img_size(opt.imgsz, gs, floor=gs * 2)

    if RANK == -1 and batch_size == -1:
        batch_size = check_train_batch_size(model, imgsz, amp)
        loggers.on_params_update({"batch_size": batch_size})

    nbs = 64
    accumulate = max(round(nbs / batch_size), 1)
    hyp['weight_decay'] *= batch_size * accumulate / nbs
    optimizer = smart_optimizer(model, opt.optimizer, hyp['lr0'], hyp['momentum'], hyp['weight_decay'])

    if opt.cos_lr:
        lf = one_cycle(1, hyp['lrf'], epochs)
    else:
        lf = lambda x: (1 - x / epochs) * (1.0 - hyp['lrf']) + hyp['lrf']
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    ema = ModelEMA(model) if RANK in {-1, 0} else None

    best_fitness, start_epoch = 0.0, 0
    if pretrained:
        if resume:
            best_fitness, start_epoch, epochs = smart_resume(ckpt, optimizer, ema, weights, epochs, resume)
        del ckpt, csd

    if cuda and RANK == -1 and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    if opt.sync_bn and cuda and RANK != -1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)

    train_loader, dataset = create_dataloader(train_path,
                                              imgsz, batch_size // WORLD_SIZE, gs, single_cls,
                                              hyp=hyp, augment=True,
                                              cache=None if opt.cache == 'val' else opt.cache,
                                              rect=opt.rect, rank=LOCAL_RANK, workers=workers,
                                              image_weights=opt.image_weights, quad=opt.quad,
                                              prefix=colorstr('train: '), shuffle=True)
    labels = np.concatenate(dataset.labels, 0)
    mlc = int(labels[:, 0].max())
    assert mlc < nc

    if RANK in {-1, 0}:
        val_loader = create_dataloader(val_path, imgsz, batch_size // WORLD_SIZE * 2, gs, single_cls,
                                       hyp=hyp, cache=None if noval else opt.cache, rect=True, rank=-1,
                                       workers=workers * 2, pad=0.5, prefix=colorstr('val: '))[0]
        if not resume:
            if not opt.noautoanchor:
                check_anchors(dataset, model=model, thr=hyp['anchor_t'], imgsz=imgsz)
            model.half().float()
        callbacks.run('on_pretrain_routine_end', labels, names)

    if cuda and RANK != -1:
        model = smart_DDP(model)

    nl = de_parallel(model).model[-1].nl
    hyp['box'] *= 3 / nl
    hyp['cls'] *= nc / 80 * 3 / nl
    hyp['obj'] *= (imgsz / 640) ** 2 * 3 / nl
    hyp['label_smoothing'] = opt.label_smoothing
    model.nc = nc
    model.hyp = hyp
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc
    model.names = names

    # 蒸馏损失
    distill_criterion = SimpleDistillLoss(temperature=distill_temperature, alpha=distill_alpha)
    LOGGER.info(colorstr('Knowledge Distillation: ') + 
                f'Teacher={teacher_weights}, Alpha={distill_alpha}, T={distill_temperature}')

    t0 = time.time()
    nb = len(train_loader)
    nw = max(round(hyp['warmup_epochs'] * nb), 100)
    last_opt_step = -1
    maps = np.zeros(nc)
    results = (0, 0, 0, 0, 0, 0, 0)
    scheduler.last_epoch = start_epoch - 1
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    stopper, stop = EarlyStopping(patience=opt.patience), False
    compute_loss = ComputeLoss(model)
    callbacks.run('on_train_start')
    
    amp = check_amp(model)
    
    LOGGER.info(f'Image sizes {imgsz}\nUsing {train_loader.num_workers * WORLD_SIZE} workers\n'
                f"Results to {colorstr('bold', save_dir)}\n"
                f'Starting KD training for {epochs} epochs...')
    
    for epoch in range(start_epoch, epochs):
        callbacks.run('on_train_epoch_start')
        model.train()

        if opt.image_weights:
            cw = model.class_weights.cpu().numpy() * (1 - maps) ** 2 / nc
            iw = labels_to_image_weights(dataset.labels, nc=nc, class_weights=cw)
            dataset.indices = random.choices(range(dataset.n), weights=iw, k=dataset.n)

        mloss = torch.zeros(4, device=device)
        if RANK != -1:
            train_loader.sampler.set_epoch(epoch)
        pbar = enumerate(train_loader)
        LOGGER.info(('\n' + '%11s' * 8) % ('Epoch', 'GPU_mem', 'box_loss', 'obj_loss', 'cls_loss', 'distill_loss', 'Instances', 'Size'))
        if RANK in {-1, 0}:
            pbar = tqdm(pbar, total=nb, bar_format=TQDM_BAR_FORMAT)
        optimizer.zero_grad()
        
        for i, (imgs, targets, paths, _) in pbar:
            callbacks.run('on_train_batch_start')
            ni = i + nb * epoch
            imgs = imgs.to(device, non_blocking=True).float() / 255

            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, np.interp(ni, xi, [1, nbs / batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 0 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])

            if opt.multi_scale:
                sz = random.randrange(imgsz * 0.5, imgsz * 1.5 + gs) // gs * gs
                sf = sz / max(imgs.shape[2:])
                if sf != 1:
                    ns = [math.ceil(s * sf / gs) * gs for s in imgs.shape[2:]]
                    imgs = nn.functional.interpolate(imgs, size=ns, mode='bilinear', align_corners=False)

            with torch.cuda.amp.autocast(enabled=amp):
                # 学生模型前向
                student_preds = model(imgs)
                student_loss, loss_items = compute_loss(student_preds, targets)
                
                # 教师模型前向
                with torch.no_grad():
                    teacher_preds = teacher_model(imgs)
                
                # 蒸馏损失
                distill_loss = distill_criterion(student_preds, teacher_preds)
                loss = student_loss + distill_loss

            scaler.scale(loss).backward()

            if ni - last_opt_step >= accumulate:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if ema:
                    ema.update_attr(model)
                last_opt_step = ni

            if RANK in {-1, 0}:
                mloss = (mloss * i + torch.cat((loss_items, distill_loss.unsqueeze(0))).detach().cpu()) / (i + 1)
                mem = f'{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G'
                pbar.set_description(('%11s' * 2 + '%11.4g' * 6) %
                                    (f'{epoch}/{epochs - 1}', mem, *mloss, imgs.shape[2].mean().item(), imgs.shape[-1]))
                callbacks.run('on_train_batch_end', ni, model, imgs, targets, paths)

        lr = [x['lr'] for x in optimizer.param_groups]
        scheduler.step()

        if RANK != -1:
            train_loader.sampler.set_epoch(epoch)

        if RANK in {-1, 0}:
            callbacks.run('on_train_epoch_end', epoch=epoch)
            ema.update_attr(model, include=['yaml', 'nc', 'hyp', 'names', 'stride', 'class_weights'])
            final_epoch = (epoch + 1 == epochs) or stopper.possible_stop
            if not noval or final_epoch:
                results, maps, _ = validate.run(data_dict, batch_size=batch_size // WORLD_SIZE * 2,
                                                imgsz=imgsz, model=ema.ema, single_cls=single_cls,
                                                dataloader=val_loader, save_dir=save_dir, plots=False,
                                                callbacks=callbacks, compute_loss=compute_loss)

            fi = fitness(np.array(results).reshape(1, -1))
            if fi > best_fitness:
                best_fitness = fi
            log_vals = list(mloss) + list(results) + lr
            callbacks.run('on_fit_epoch_end', log_vals, epoch, best_fitness, fi)

            if (not nosave) or (final_epoch and not opt.evolve):
                ckpt = {
                    'epoch': epoch, 'best_fitness': best_fitness,
                    'model': deepcopy(de_parallel(model)).half(),
                    'ema': deepcopy(ema.ema).half(),
                    'updates': ema.updates,
                    'optimizer': optimizer.state_dict(),
                    'date': datetime.now().isoformat()}

                torch.save(ckpt, last)
                if best_fitness == fi:
                    torch.save(ckpt, best)
                if opt.save_period > 0 and epoch % opt.save_period == 0:
                    torch.save(ckpt, w / f'epoch{epoch}.pt')
                del ckpt
                callbacks.run('on_model_save', last, epoch, final_epoch, best_fitness, fi)

        if RANK != -1:
            break
        stop = stopper(workflow=epochs, fitness=fi)
        if stop:
            break

    if RANK in {-1, 0}:
        LOGGER.info(f'\n{epoch - start_epoch + 1} epochs completed in {(time.time() - t0) / 3600:.3f} hours.')
        for f in last, best:
            if f.exists():
                strip_optimizer(f)
                if f is best:
                    LOGGER.info(f'\nKD training completed!')
        callbacks.run('on_train_end', last, best, plots)
        LOGGER.info(f'Best fitness: {best_fitness:.4f}')
        
    return results


def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolov5s.pt', help='student weights')
    parser.add_argument('--teacher-weights', type=str, default='yolov5m.pt', help='teacher weights')
    parser.add_argument('--cfg', type=str, default='', help='model.yaml path')
    parser.add_argument('--data', type=str, default='data/coco128.yaml', help='dataset.yaml')
    parser.add_argument('--hyp', type=str, default='data/hyps/hyp.scratch.yaml', help='hyperparameters')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16, help='total batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='image size')
    parser.add_argument('--rect', action='store_true', help='rectangular training')
    parser.add_argument('--resume', nargs='?', const=True, default=False, help='resume')
    parser.add_argument('--nosave', action='store_true', help='only save final')
    parser.add_argument('--noval', action='store_true', help='only validate final')
    parser.add_argument('--noautoanchor', action='store_true', help='disable autoanchor')
    parser.add_argument('--noplots', action='store_true', help='no plots')
    parser.add_argument('--evolve', type=int, nargs='?', const=300, help='evolve')
    parser.add_argument('--cache', type=str, nargs='?', const='ram', help='cache images')
    parser.add_argument('--image-weights', action='store_true', help='weighted images')
    parser.add_argument('--device', default='', help='cuda device')
    parser.add_argument('--multi-scale', action='store_true', help='multi scale')
    parser.add_argument('--single-cls', action='store_true', help='single class')
    parser.add_argument('--optimizer', type=str, choices=['SGD', 'Adam', 'AdamW'], default='SGD')
    parser.add_argument('--sync-bn', action='store_true', help='SyncBatchNorm')
    parser.add_argument('--workers', type=int, default=8, help='workers')
    parser.add_argument('--project', default='runs/train', help='save to project/name')
    parser.add_argument('--name', default='exp', help='save to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing ok')
    parser.add_argument('--quad', action='store_true', help='quad dataloader')
    parser.add_argument('--cos-lr', action='store_true', help='cosine LR')
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--freeze', nargs='+', type=int, default=[0])
    parser.add_argument('--save-period', type=int, default=-1)
    parser.add_argument('--local_rank', type=int, default=-1)
    
    # 蒸馏参数
    parser.add_argument('--distill-alpha', type=float, default=0.5, help='distillation loss weight')
    parser.add_argument('--distill-temperature', type=float, default=4.0, help='distillation temperature')
    
    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt


def main(opt, callbacks=Callbacks()):
    if RANK in {-1, 0}:
        print_args(FILE.stem, opt)

    if opt.resume and not opt.evolve:
        ckpt = opt.resume if isinstance(opt.resume, str) else get_latest_run()
        assert os.path.isfile(ckpt)
        with open(Path(ckpt).parent.parent / 'opt.yaml', errors='ignore') as f:
            opt = argparse.Namespace(**yaml.safe_load(f))
        opt.cfg, opt.weights, opt.resume = '', ckpt, True

    device = select_device(opt.device, batch_size=opt.batch_size)
    if LOCAL_RANK != -1:
        assert torch.cuda.device_count() > LOCAL_RANK
        torch.cuda.set_device(LOCAL_RANK)
        device = torch.device('cuda', LOCAL_RANK)
        dist.init_process_group(backend="nccl" if dist.is_nccl_available() else "gloo")

    if not opt.evolve:
        train_kd(opt.hyp, opt, device, callbacks)
    else:
        LOGGER.info(f'Starting {opt.evolve} generations of evolution...')


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)
