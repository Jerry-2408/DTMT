import os
import torch
import time
import argparse
from core.dataset import MMDataLoader
from core.scheduler import get_scheduler
from core.utils import AverageMeter, setup_seed, results_recorder, dict_to_namespace, ConfigLogging, save_print_results
from models.dtmt import build_model
from core.metric import MetricsTop
import yaml
from tqdm import tqdm


parser = argparse.ArgumentParser() 
parser.add_argument('--config_file', type=str, default='configs/sims.yaml') 
parser.add_argument('--seed', type=int, default=-1) 
parser.add_argument('--gpu_id', type=int, default=0)
opt = parser.parse_args()

with open(opt.config_file) as f:
    args = yaml.load(f, Loader=yaml.FullLoader)
args = dict_to_namespace(args)

seed = args.base.seed if opt.seed == -1 else opt.seed
gpu_id = args.base.gpu_id if opt.gpu_id == -1 else opt.gpu_id

# print('-----------------args-----------------')
# print(args)
# print('-------------------------------------')

gpu_id = str(gpu_id)
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
print(f"Device: {device} ({gpu_id})")

def main():
    setup_seed(seed)
    log_path = os.path.join(".", "log", args.dataset.datasetName.upper())
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    save_path = os.path.join(args.base.ckpt_root, args.base.project_name)
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 创建logger
    log_file = os.path.join(log_path, time.strftime('%Y-%m-%d-%H-%M-%S' + '.log'))
    logger = ConfigLogging(log_file)
    logger.info(args)  # 保存当前模型参数

    model = build_model(args).to(device)

    dataLoader = MMDataLoader(args)

    optimizer = torch.optim.AdamW(model.parameters(),
                                 lr=args.base.lr,
                                 weight_decay=args.base.weight_decay)

    scheduler_warmup = get_scheduler(optimizer, args)

    loss_fn = torch.nn.MSELoss()

    metrics_fn = MetricsTop().getMetics(args.dataset.datasetName)

    training_results_recorder = results_recorder()
    validation_results_recorder = results_recorder()
    test_results_recorder = results_recorder()

    for epoch in range(1, args.base.n_epochs+1):
        training_ret = train(model, dataLoader['train'], optimizer, loss_fn, epoch, metrics_fn)
        validation_ret = evaluate(model, dataLoader['valid'], loss_fn, epoch, metrics_fn)
        test_ret = evaluate(model, dataLoader['test'], loss_fn, epoch, metrics_fn)

        training_results_recorder.update(training_ret['results'], epoch)
        validation_results_recorder.update(validation_ret['results'], epoch)
        test_results_recorder.update(test_ret['results'], epoch)
        best_validation_results = validation_results_recorder.get_best_results()
        best_test_results = test_results_recorder.get_best_results()

        save_print_results(args, logger, training_ret['results'], validation_ret['results'], test_ret['results'], best_validation_results, best_test_results, epoch)

        scheduler_warmup.step()


def train(model, data_loader, optimizer, loss_fn, epoch, metrics_fn):
    train_pbar = tqdm(data_loader)
    loss_recorder = AverageMeter()

    y_pred, y_true = [], []

    model.train()
    for data in train_pbar:
        text, visual, audio = data['text'].to(device), data['vision'].to(device), data['audio'].to(device)
        label = data['labels']['M'].to(device)
        label = label.view(-1, 1)
        batchsize = text.shape[0]

        output, t_pred, v_pred, a_pred, t_score, v_score, a_score, ratio, nce_loss = model(text, visual, audio, label)

        loss = loss_fn(output, label)
        loss_t = loss_fn(t_pred, label) + loss_fn(t_score, ratio['T'])
        loss_v = loss_fn(v_pred, label) + loss_fn(v_score, ratio['V'])
        loss_a = loss_fn(a_pred, label) + loss_fn(a_score, ratio['A'])

        loss += args.model.a * loss_t + args.model.b * loss_v + args.model.c * loss_a + args.model.d * nce_loss

        loss_recorder.update(loss.item(), batchsize)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        y_pred.append(output.cpu())
        y_true.append(label.cpu())

        train_pbar.set_description('train')
        train_pbar.set_postfix({'epoch': '{}'.format(epoch),
                                'loss': '{:.5f}'.format(loss_recorder.value_avg),
                                'lr:': '{:.2e}'.format(optimizer.state_dict()['param_groups'][0]['lr'])})

    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics_fn(pred, true)

    return {'results': results, 'loss_recorder': loss_recorder} 


def evaluate(model, data_loader, loss_fn, epoch, metrics_fn):
    test_pbar = tqdm(data_loader)
    loss_recorder = AverageMeter()
    y_pred, y_true = [], []

    model.eval()
    with torch.no_grad():
        for data in test_pbar:
            text, visual, audio = data['text'].to(device), data['vision'].to(device), data['audio'].to(device)
            label = data['labels']['M'].to(device)
            label = label.view(-1, 1)
            batchsize = text.shape[0]

            output, t_pred, v_pred, a_pred, t_score, v_score, a_score, ratio, nce_loss = model(text, visual, audio, None)
            loss = loss_fn(output, label)

            print(ratio)

            y_pred.append(output.cpu())
            y_true.append(label.cpu())

            loss_recorder.update(loss.item(), batchsize)

            test_pbar.set_description('eval')
            test_pbar.set_postfix({'epoch': '{}'.format(epoch),
                                   'loss': '{:.5f}'.format(loss_recorder.value_avg)})

    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics_fn(pred, true)

    return {'results': results, 'loss_recorder': loss_recorder} 

if __name__ == '__main__':
    main()
