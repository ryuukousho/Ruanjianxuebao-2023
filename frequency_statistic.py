from utils import *
from torch import optim
import torch
from config import args
import scipy.sparse as sp
from evolution import calc_raw_mrr, calc_filtered_test_mrr
from torch.nn import functional as F
import time
import warnings
warnings.filterwarnings(action='ignore')


torch.set_num_threads(2)
use_cuda = args.gpu >= 0 and torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")

train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt')
test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')
dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'valid.txt')

all_times = np.concatenate([train_times, dev_times, test_times])
train_dev_times = np.concatenate([train_times, dev_times])
train_dev_test_times = np.concatenate([train_times, dev_times, test_times])

num_e, num_r = get_total_number('./data/{}'.format(args.dataset), 'stat.txt')
num_times = int(max(all_times) / args.time_stamp) + 1
print('num_times', num_times)

test_samples = []
for tim in test_times:
    print(str(tim) + '\t' + str(max(test_times)))
    data = get_data_with_t(test_data, tim)
    test_samples.append(len(data)) # 每个时间戳的事实数量

batch_size = args.batch_size

if args.ent_prediction:
    start_obj_time = time.time()
    print("\nstart object testing:")
    obj_test_mrr, obj_test_hits1, obj_test_hits3, obj_test_hits10 = 0, 0, 0, 0
    test_sample_read_obj = 0
    test_sample_end_obj = 0

    for test_samples_tim in range(len(test_samples)): # 对于每个测试集的时间戳
        test_sample_end_obj += test_samples[test_samples_tim] # test集第一个时间戳的事实数量
        test_sample_data = test_data[test_sample_read_obj:test_sample_end_obj, :] # 取第一个时间戳的所有事实
        n_batch = (test_sample_data.shape[0] + batch_size - 1) // batch_size

        aTemp = int(test_times[test_samples_tim])
        idx = 0
        for index, i in enumerate(train_dev_test_times):
            if i == aTemp:
                idx = index

        all_tail_seq_obj = sp.csr_matrix(([], ([], [])), shape=(num_e * num_r, num_e))
        # current timestamp 处理看不见的实体
        if args.current:
            if args.dataset == 'YAGO' or 'WIKI':
                current_timestamp_obj = sp.load_npz('./data/{}/history_seq/h_r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx]))
                all_tail_seq_obj = all_tail_seq_obj + current_timestamp_obj
            else:
                pass

        # 统计his_len长度的当前时间戳的历史频次统计
        if args.dataset == 'WIKI' or 'YAGO':
            for his_time_idx in range(args.his_len):
                last_train_dev_test_appear_times_obj = sp.load_npz('./data/{}/history_seq/h_r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx - 1 - his_time_idx]))
                all_tail_seq_obj = all_tail_seq_obj + last_train_dev_test_appear_times_obj
        elif args.dataset == 'ICEWS14':
            # current = sp.load_npz('./data/{}/history_seq/h_r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx]))
            print()
            for current_time_idx in range(1, train_dev_test_times[idx]):
                current_train_dev_test_appear_times_obj = sp.load_npz('./data/{}/history_seq/h_r_history_seq_{}.npz'.format(args.dataset, current_time_idx))
                all_tail_seq_obj = all_tail_seq_obj + current_train_dev_test_appear_times_obj
            # all_tail_seq_obj = all_tail_seq_obj - current

        # 按batch进行处理
        for idx in range(n_batch):
            test_batch_start = idx * batch_size
            test_batch_end = min(test_sample_data.shape[0], (idx + 1) * batch_size)
            test_batch_data = test_sample_data[test_batch_start: test_batch_end]

            test_label = torch.LongTensor(test_batch_data[:, 2])
            seq_idx = test_batch_data[:, 0] * num_r + test_batch_data[:, 1]

            # 求解history_appear_times
            history_tail_seq_obj = torch.Tensor(all_tail_seq_obj[seq_idx].todense())
            one_hot_tail_seq_obj = history_tail_seq_obj.masked_fill(history_tail_seq_obj != 0, 1)

            test_label, one_hot_tail_seq_obj, history_tail_seq_obj = test_label.to(device), one_hot_tail_seq_obj.to(device), history_tail_seq_obj.to(device)
            # 计算test_score
            history_mask_obj = torch.tensor(np.array(one_hot_tail_seq_obj.cpu() == 0, dtype=float) * (-100)) # 将历史中没有出现过的给以较低得分
            if use_cuda:
                history_mask_obj = history_mask_obj.to(device)
            temp_mask = torch.tensor(np.array(one_hot_tail_seq_obj.cpu() == 0, dtype=float) * (-1e9))
            if use_cuda:
                temp_mask = temp_mask.to(device)
            history_frequency_obj = F.softmax(history_tail_seq_obj + temp_mask, dim=1) * 0.5  # (batch_size, output_dim)
            test_score = history_frequency_obj + history_mask_obj

            if args.raw:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(test_score, test_label, hits=[1, 3, 10])
            else:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_test_mrr(num_e, test_score,
                                                                                   torch.LongTensor(train_data),
                                                                                   torch.LongTensor(dev_data),
                                                                                   torch.LongTensor(test_data),
                                                                                   torch.LongTensor(test_batch_data),
                                                                                   entity='object',
                                                                                   hits=[1, 3, 10])
            obj_test_mrr += tim_mrr * len(test_batch_data)
            obj_test_hits1 += tim_hits1 * len(test_batch_data)
            obj_test_hits3 += tim_hits3 * len(test_batch_data)
            obj_test_hits10 += tim_hits10 * len(test_batch_data)
        test_sample_read_obj += test_samples[test_samples_tim]
    obj_test_mrr = obj_test_mrr / test_data.shape[0]
    obj_test_hits1 = obj_test_hits1 / test_data.shape[0]
    obj_test_hits3 = obj_test_hits3 / test_data.shape[0]
    obj_test_hits10 = obj_test_hits10 / test_data.shape[0]
    end_obj_time = time.time()
    print("test object-- Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
          format(obj_test_mrr, obj_test_hits1, obj_test_hits3, obj_test_hits10))
    obj_time = end_obj_time - start_obj_time

    start_sub_time = time.time()
    print("\nstart subject testing:")
    sub_test_mrr, sub_test_hits1, sub_test_hits3, sub_test_hits10 = 0, 0, 0, 0
    test_sample_read_sub = 0
    test_sample_end_sub = 0

    for test_samples_tim in range(len(test_samples)): # 对于每个测试集的时间戳
        test_sample_end_sub += test_samples[test_samples_tim] # test集第一个时间戳的事实数量
        test_sample_data = test_data[test_sample_read_sub:test_sample_end_sub, :] # 取第一个时间戳的所有事实
        n_batch = (test_sample_data.shape[0] + batch_size - 1) // batch_size

        aTemp = int(test_times[test_samples_tim])
        idx = 0
        for index, i in enumerate(train_dev_test_times):
            if i == aTemp:
                idx = index

        all_tail_seq_sub = sp.csr_matrix(([], ([], [])), shape=(num_e * num_r, num_e))
        # current timestamp 处理看不见的实体
        if args.current:
            if args.dataset == 'WIKI' or 'YAGO':
                current_timestamp_sub = sp.load_npz('./data/{}/history_seq_sub/r_t_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx]))
                all_tail_seq_sub = all_tail_seq_sub + current_timestamp_sub
            else:
                pass

        # 统计his_len长度的当前时间戳的历史频次统计
        if args.dataset == 'WIKI' or 'YAGO':
            for his_time_idx in range(args.his_len):
                last_train_dev_test_appear_times_sub = sp.load_npz('./data/{}/history_seq_sub/r_t_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx - 1 - his_time_idx]))
                all_tail_seq_sub = all_tail_seq_sub + last_train_dev_test_appear_times_sub
        elif args.dataset == 'ICEWS14':
            # current = sp.load_npz('./data/{}/history_seq_sub/r_t_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx]))
            for current_time_idx in range(1, train_dev_test_times[idx]):
                current_train_dev_test_appear_times_sub = sp.load_npz('./data/{}/history_seq_sub/r_t_history_seq_{}.npz'.format(args.dataset, current_time_idx))
                all_tail_seq_sub = all_tail_seq_sub + current_train_dev_test_appear_times_sub
            # all_tail_seq_sub = all_tail_seq_sub - current

        for idx in range(n_batch):
            test_batch_start = idx * batch_size
            test_batch_end = min(test_sample_data.shape[0], (idx + 1) * batch_size)
            test_batch_data = test_sample_data[test_batch_start: test_batch_end]

            test_label = torch.LongTensor(test_batch_data[:, 0])
            seq_idx = test_batch_data[:, 2] * num_r + test_batch_data[:, 1]
            # 求解history_appear_times
            history_tail_seq_sub = torch.Tensor(all_tail_seq_sub[seq_idx].todense())
            one_hot_tail_seq_sub = history_tail_seq_sub.masked_fill(history_tail_seq_sub != 0, 1)

            test_label, one_hot_tail_seq_sub, history_tail_seq_sub = test_label.to(device), one_hot_tail_seq_sub.to(device), history_tail_seq_sub.to(device)
            # 计算test_score
            history_mask_sub = torch.tensor(np.array(one_hot_tail_seq_sub.cpu() == 0, dtype=float) * (-100))  # 将历史中没有出现过的给以较低得分
            if use_cuda:
                history_mask_sub = history_mask_sub.to(device)
            temp_mask = torch.tensor(np.array(one_hot_tail_seq_sub.cpu() == 0, dtype=float) * (-1e9))
            if use_cuda:
                temp_mask = temp_mask.to(device)
            history_frequency_sub = F.softmax(history_tail_seq_sub + temp_mask, dim=1) * 0.5  # (batch_size, output_dim)
            test_score = history_frequency_sub + history_mask_sub

            if args.raw:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(test_score, test_label, hits=[1, 3, 10])
            else:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_test_mrr(num_e, test_score,
                                                                                   torch.LongTensor(train_data),
                                                                                   torch.LongTensor(dev_data),
                                                                                   torch.LongTensor(test_data),
                                                                                   torch.LongTensor(test_batch_data),
                                                                                   entity='subject',
                                                                                   hits=[1, 3, 10])
            sub_test_mrr += tim_mrr * len(test_batch_data)
            sub_test_hits1 += tim_hits1 * len(test_batch_data)
            sub_test_hits3 += tim_hits3 * len(test_batch_data)
            sub_test_hits10 += tim_hits10 * len(test_batch_data)
        test_sample_read_sub += test_samples[test_samples_tim]
    sub_test_mrr = sub_test_mrr / test_data.shape[0]
    sub_test_hits1 = sub_test_hits1 / test_data.shape[0]
    sub_test_hits3 = sub_test_hits3 / test_data.shape[0]
    sub_test_hits10 = sub_test_hits10 / test_data.shape[0]
    end_sub_time = time.time()
    print("test subject-- Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
          format(sub_test_mrr, sub_test_hits1, sub_test_hits3, sub_test_hits10))
    sub_time = end_sub_time - start_sub_time

    test_mrr = (obj_test_mrr + sub_test_mrr) / 2
    test_hits1 = (obj_test_hits1 + sub_test_hits1) / 2
    test_hits3 = (obj_test_hits3 + sub_test_hits3) / 2
    test_hits10 = (obj_test_hits10 + sub_test_hits10) / 2
    print("\n\nfinal entity test --| Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
          format(test_mrr, test_hits1, test_hits3, test_hits10))
    print("test time:" + str(obj_time + sub_time))

if args.rel_prediction:
    start_rel_time = time.time()
    print("\nstart relation testing:")
    rel_test_mrr, rel_test_hits1, rel_test_hits3, rel_test_hits10 = 0, 0, 0, 0
    test_sample_read_rel = 0
    test_sample_end_rel = 0

    for test_samples_tim in range(len(test_samples)): # 对于每个测试集的时间戳
        test_sample_end_rel += test_samples[test_samples_tim] # test集第一个时间戳的事实数量
        test_sample_data = test_data[test_sample_read_rel:test_sample_end_rel, :] # 取第一个时间戳的所有事实
        n_batch = (test_sample_data.shape[0] + batch_size - 1) // batch_size

        # 计算当前时间戳的idx
        aTemp = int(test_times[test_samples_tim])
        idx = 0
        for index, i in enumerate(train_dev_test_times):
            if i == aTemp:
                idx = index

        all_tail_seq_rel = sp.csr_matrix(([], ([], [])), shape=(num_e * num_e, num_r))
        # current timestamp 处理看不见的实体
        if args.current:
            if args.dataset == 'WIKI':
                current_timestamp_rel = sp.load_npz('./data/{}/history_seq_rel/r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx]))
                all_tail_seq_rel = all_tail_seq_rel + current_timestamp_rel
            else:
                pass

        # 统计his_len长度的当前时间戳的历史频次统计
        if args.dataset == 'WIKI' or 'YAGO':
            for his_time_idx in range(args.his_len):
                current_train_dev_test_appear_times_rel = sp.load_npz('./data/{}/history_seq_rel/r_history_seq_{}.npz'.format(args.dataset, train_dev_test_times[idx - 1 - his_time_idx]))
                all_tail_seq_rel = all_tail_seq_rel + current_train_dev_test_appear_times_rel
        elif args.dataset == 'ICEWS14':
            for his_time_idx in range(1, 366):
                current_train_dev_test_appear_times_rel = sp.load_npz('./data/{}/history_seq_rel/r_history_seq_{}.npz'.format(args.dataset, his_time_idx))
                all_tail_seq_rel = all_tail_seq_rel + current_train_dev_test_appear_times_rel

        # 按batch进行处理
        for idx in range(n_batch):
            test_batch_start = idx * batch_size
            test_batch_end = min(test_sample_data.shape[0], (idx + 1) * batch_size)
            test_batch_data = test_sample_data[test_batch_start: test_batch_end]

            test_label = torch.LongTensor(test_batch_data[:, 1])
            seq_idx = test_batch_data[:, 0] * num_e + test_batch_data[:, 2]

            # 求解history_appear_times
            history_tail_seq_rel = torch.Tensor(all_tail_seq_rel[seq_idx].todense())
            one_hot_tail_seq_rel = history_tail_seq_rel.masked_fill(history_tail_seq_rel != 0, 1)

            test_label, one_hot_tail_seq_rel, history_tail_seq_rel = test_label.to(device), one_hot_tail_seq_rel.to(device), history_tail_seq_rel.to(device)
            # 计算test_score
            history_mask_rel = torch.tensor(np.array(one_hot_tail_seq_rel.cpu() == 0, dtype=float) * (-100))  # 将历史中没有出现过的给以较低得分
            if use_cuda:
                history_mask_rel = history_mask_rel.to(device)
            temp_mask = torch.tensor(np.array(one_hot_tail_seq_rel.cpu() == 0, dtype=float) * (-1e9))
            if use_cuda:
                temp_mask = temp_mask.to(device)
            history_frequency_rel = F.softmax(history_tail_seq_rel + temp_mask, dim=1) * 0.5  # (batch_size, output_dim)
            test_score = history_frequency_rel + history_mask_rel

            if args.raw:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_raw_mrr(test_score, test_label, hits=[1, 3, 10])
            else:
                tim_mrr, tim_hits1, tim_hits3, tim_hits10 = calc_filtered_test_mrr(num_e, test_score,
                                                                                   torch.LongTensor(train_data),
                                                                                   torch.LongTensor(dev_data),
                                                                                   torch.LongTensor(test_data),
                                                                                   torch.LongTensor(test_batch_data),
                                                                                   entity='object',
                                                                                   hits=[1, 3, 10])
            rel_test_mrr += tim_mrr * len(test_batch_data)
            rel_test_hits1 += tim_hits1 * len(test_batch_data)
            rel_test_hits3 += tim_hits3 * len(test_batch_data)
            rel_test_hits10 += tim_hits10 * len(test_batch_data)
        test_sample_read_rel += test_samples[test_samples_tim]
    rel_test_mrr = rel_test_mrr / test_data.shape[0]
    rel_test_hits1 = rel_test_hits1 / test_data.shape[0]
    rel_test_hits3 = rel_test_hits3 / test_data.shape[0]
    rel_test_hits10 = rel_test_hits10 / test_data.shape[0]
    end_rel_time = time.time()
    print("test object-- Best MRR {:.4f} | Hits@1 {:.4f} | Hits@3 {:.4f} | Hits@10 {:.4f}".
          format(rel_test_mrr, rel_test_hits1, rel_test_hits3, rel_test_hits10))
    rel_time = end_rel_time - start_rel_time
    print(rel_time)