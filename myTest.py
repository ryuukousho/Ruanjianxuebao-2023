
id2entity = dict()
with open('./data/YAGO/entity2id.txt', 'r', encoding='utf-8') as oe:
    for line in oe:
        id2entity[int(line.split()[1])] = line.split()[0]

print(id2entity)