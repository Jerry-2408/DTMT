'''
* @name: utils.py
* @description: Other functions.
'''


import os
import random
import numpy as np
import torch
from types import SimpleNamespace
from tabulate import tabulate
import logging

class AverageMeter(object):
    def __init__(self):
        self.value = 0
        self.value_avg = 0
        self.value_sum = 0
        self.count = 0

    def reset(self):
        self.value = 0
        self.value_avg = 0
        self.value_sum = 0
        self.count = 0

    def update(self, value, count):
        self.value = value
        self.value_sum += value * count
        self.count += count
        self.value_avg = self.value_sum / self.count


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class results_recorder(object):
    def __init__(self):
        self.best_results_one_epoch = {}
        # ['Has0_acc_2', 'Non0_acc_2', 'Mult_acc_2', 'Mult_acc_3', 'Mult_acc_5', 'Mult_acc_7', 'MAE', 'Corr']
        self.key_eval_one_epoch = 'MAE'
        self.best_results_all_epochs = {}
        self.epoch = None
        self.results = None

    def update(self, results, epoch):
        self.results = results
        self.epoch = epoch
        self.compute_best_results_one_epochs()
        self.compute_best_results_all_epochs()

    def get_best_results(self):
        return {'best_results_one_epoch': self.best_results_one_epoch, 'best_results_all_epochs': self.best_results_all_epochs}
    
    def compute_best_results_one_epochs(self):
        if self.epoch == 1:
            self.best_results_one_epoch['epoch'] = 1
            for key, value in self.results.items():
                self.best_results_one_epoch[key] = value

        elif self.results['MAE'] < self.best_results_one_epoch['MAE']:
            self.best_results_one_epoch['epoch'] = self.epoch
            for key, value in self.results.items():
                self.best_results_one_epoch[key] = value

        else:
            pass

    def compute_best_results_all_epochs(self):
        if self.epoch == 1:
            for key, value in self.results.items():
                self.best_results_all_epochs[key] = value
        else:
            for key, value in self.results.items():
                if (key == 'Has0_acc_2') and (value > self.best_results_all_epochs[key]):
                    self.best_results_all_epochs[key] = value
                    self.best_results_all_epochs['Has0_F1_score'] = self.results['Has0_F1_score']

                elif (key == 'Non0_acc_2') and (value > self.best_results_all_epochs[key]):
                    self.best_results_all_epochs[key] = value
                    self.best_results_all_epochs['Non0_F1_score'] = self.results['Non0_F1_score']
                
                elif key == 'MAE' and value < self.best_results_all_epochs[key]:
                    self.best_results_all_epochs[key] = value
                    self.best_results_all_epochs['Corr'] = self.results['Corr']

                elif key == 'Mult_acc_2' and (value > self.best_results_all_epochs[key]):
                    self.best_results_all_epochs[key] = value
                    self.best_results_all_epochs['F1_score'] = self.results['F1_score']

                elif key == 'Mult_acc_3' or key == 'Mult_acc_5' or key == 'Mult_acc_7' or key == 'Corr':
                    if value > self.best_results_all_epochs[key]:
                        self.best_results_all_epochs[key] = value

                else:
                    pass
        

def save_model(save_path, epoch, model, optimizer):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_file_path = os.path.join(save_path, 'epoch_{}.pth'.format(epoch))
    states = {
        'epoch': epoch + 1,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    torch.save(states, save_file_path)

def ConfigLogging(file_path):
    # 创建一个 logger
    logger = logging.getLogger("save_option_results")
    logger.setLevel(logging.DEBUG)

    # 创建一个handler，用于写入日志文件
    fh = logging.FileHandler(filename=file_path, encoding='utf8')
    fh.setLevel(logging.DEBUG)

    # 再创建一个handler，用于输出到控制台
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)

    # 定义handler的输出格式
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    # 给logger添加handler
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger

def save_print_results(args, logger, train_re, valid_re, test_re, best_validation_results, best_test_results, epoch):
    if args.dataset.datasetName in ['mosi', 'mosei']:
        results = [
            [f"Train-{epoch}", train_re["MAE"], train_re["Corr"], train_re["Mult_acc_7"], train_re["Has0_acc_2"], train_re["Non0_acc_2"], train_re["Has0_F1_score"], train_re["Non0_F1_score"]],
            [f"Valid-{epoch}", valid_re["MAE"], valid_re["Corr"], valid_re["Mult_acc_7"], valid_re["Has0_acc_2"], valid_re["Non0_acc_2"], valid_re["Has0_F1_score"], valid_re["Non0_F1_score"]],
            [f"Test-{epoch}", test_re["MAE"], test_re["Corr"], test_re["Mult_acc_7"], test_re["Has0_acc_2"], test_re["Non0_acc_2"], test_re["Has0_F1_score"], test_re["Non0_F1_score"]]
        ]
        headers = ["Phase", "MAE", "Corr", "Acc-7", "Acc-2", "Acc-2-N0", "F1", "F1-N0"]

    else:
        results = [
            [f"Train-{epoch}", train_re["MAE"], train_re["Corr"], train_re["Mult_acc_2"], train_re["Mult_acc_3"],
             train_re["Mult_acc_5"], train_re["F1_score"]],
            [f"Valid-{epoch}", valid_re["MAE"], valid_re["Corr"], valid_re["Mult_acc_2"], valid_re["Mult_acc_3"],
             valid_re["Mult_acc_5"], valid_re["F1_score"]],
            [f"Test-{epoch}", test_re["MAE"], test_re["Corr"], test_re["Mult_acc_2"], test_re["Mult_acc_3"],
             test_re["Mult_acc_5"], test_re["F1_score"]]
        ]
        headers = ["Phase", "MAE", "Corr", "Acc-2", "Acc-3", "Acc-5", "F1"]

    best_test_one = [
        [v for v in best_test_results['best_results_one_epoch'].values()]
    ]

    best_test_one_headers = [k for k in best_test_results['best_results_one_epoch'].keys()]

    best_test_all = [
        [v for v in best_test_results['best_results_all_epochs'].values()]
    ]

    best_best_all_headers = [k for k in best_test_results['best_results_all_epochs'].keys()]

    table = '\n' + tabulate(results, headers, tablefmt="grid") + '\n'

    best_test_one_table = '\n' + '|-best_test_one_table-|' + '\n' + tabulate(best_test_one, best_test_one_headers, tablefmt="grid") + '\n'

    best_test_all__table = '\n' + '|-best_test_all_table-|' + '\n' + tabulate(best_test_all, best_best_all_headers, tablefmt="grid") + '\n'

    logger.info(table.replace('\n', '\n\n'))

    logger.info(best_test_one_table.replace('\n', '\n\n'))

    logger.info(best_test_all__table.replace('\n', '\n\n'))


def dict_to_namespace(d):
    """Recursively converts a dictionary and its nested dictionaries to a Namespace."""
    for k, v in d.items():
        if isinstance(v, dict):
            d[k] = dict_to_namespace(v)
    return SimpleNamespace(**d)
