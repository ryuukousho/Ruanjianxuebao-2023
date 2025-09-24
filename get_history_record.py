import os
import numpy as np
import scipy.sparse as sp
from config import args
from tqdm import tqdm

# python get_history_record.py --dataset YAGO
# python get_history_record.py --dataset WIKI
def load_quadruples(inPath, fileName, fileName2=None):
    with open(os.path.join(inPath, fileName), 'r') as fr:
        quadrupleList = []
        times = set()
        for line in fr:
            line_split = line.split()
            head = int(line_split[0])
            tail = int(line_split[2])
            rel = int(line_split[1])
            time = int(line_split[3])
            quadrupleList.append([head, rel, tail, time])
            times.add(time)
    if fileName2 is not None:
        with open(os.path.join(inPath, fileName2), 'r') as fr:
            for line in fr:
                line_split = line.split()
                head = int(line_split[0])
                tail = int(line_split[2])
                rel = int(line_split[1])
                time = int(line_split[3])
                quadrupleList.append([head, rel, tail, time])
                times.add(time)
    times = list(times)
    times.sort() # 从小到大排序

    return np.asarray(quadrupleList), np.asarray(times)

def get_total_number(inPath, fileName):
    with open(os.path.join(inPath, fileName), 'r') as fr:
        for line in fr:
            line_split = line.split()
            return int(line_split[0]), int(line_split[1])

def get_data_with_t(data, tim):
    triples = [[quad[0], quad[1], quad[2]] for quad in data if quad[3] == tim]
    return np.array(triples)
# [[h, r, t, time], ...] 训练集时间戳集合（从小到大）
train_data, train_times = load_quadruples('./data/{}'.format(args.dataset), 'train.txt') # 训练集事实, 时间戳（从小到大）
dev_data, dev_times = load_quadruples('./data/{}'.format(args.dataset), 'valid.txt')  # 验证集事实, 时间戳（从小到大）
test_data, test_times = load_quadruples('./data/{}'.format(args.dataset), 'test.txt')  # 测试集事实, 时间戳（从小到大）
all_data = np.concatenate((train_data, dev_data, test_data), axis=0)
all_times = np.concatenate((train_times, dev_times, test_times))
# 实体数目 关系数目
num_e, num_r = get_total_number('./data/{}'.format(args.dataset), 'stat.txt')

save_dir_obj = './data/{}/history_seq/'.format(args.dataset)
save_dir_sub = './data/{}/history_seq_sub/'.format(args.dataset)
save_dir_rel = './data/{}/history_seq_rel/'.format(args.dataset)

def mkdirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

mkdirs(save_dir_obj)
mkdirs(save_dir_sub)
mkdirs(save_dir_rel)

for tim in tqdm(all_times): # 对于每一个训练集的时间戳（从小到大）
    # 取出该时间戳下的所有训练集中的事实四元组 设为(n, 4)
    test_new_data = np.array([[quad[0], quad[1], quad[2], quad[3]] for quad in all_data if quad[3] == tim])
    # get object_entities
    row = test_new_data[:, 0] * num_r + test_new_data[:, 1] # (n,) 一维
    col = test_new_data[:, 2]
    d = np.ones(len(row))
    tail_seq = sp.csr_matrix((d, (row, col)), shape=(num_e * num_r, num_e)) # 历史矩阵的压缩存储
    sp.save_npz('./data/{}/history_seq/h_r_history_seq_{}.npz'.format(args.dataset, tim), tail_seq)
    # get subject_entities
    row1 = test_new_data[:, 2] * num_r + test_new_data[:, 1]
    col1 = test_new_data[:, 0]
    d1 = np.ones(len(row1))
    tail_seq_sub = sp.csr_matrix((d1, (row1, col1)), shape=(num_e * num_r, num_e))
    sp.save_npz('./data/{}/history_seq_sub/r_t_history_seq_{}.npz'.format(args.dataset, tim), tail_seq_sub) # 对于ICEWS14，在进行测试的时候相当于覆盖存储test到dev
    # get relations
    row2 = test_new_data[:, 0] * num_e + test_new_data[:, 2]
    col2 = test_new_data[:, 1]
    d2 = np.ones(len(row2))
    tail_seq_rel = sp.csr_matrix((d2, (row2, col2)), shape=(num_e * num_e, num_r))
    sp.save_npz('./data/{}/history_seq_rel/r_history_seq_{}.npz'.format(args.dataset, tim), tail_seq_rel)