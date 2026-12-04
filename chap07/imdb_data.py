import os
import re
import string
import random
import tarfile
import collections
import urllib.request
import torch
from types import SimpleNamespace

URL = 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'
TAR = '../../080289/chap07/data/aclImdb_v1.tar.gz'

def tokenize(text):
    # 책 7.2.1의 전처리(소문자, <br 제거, 구두점 제거)를 함께 수행
    text = text.lower().replace("<br", " ")
    toks = [''.join(c for c in w if c not in string.punctuation) for w in text.split()]
    return [t for t in toks if t]

class Vocab:
    def __init__(self, counter, max_size=None, min_freq=1, specials=('<unk>', '<pad>')):
        self.itos = list(specials)
        words = sorted([w for w, c in counter.items() if c >= min_freq and w not in specials],
                       key=lambda w: (-counter[w], w))
        self.itos += words[:max_size] if max_size else words
        self.stoi = collections.defaultdict(int, {w: i for i, w in enumerate(self.itos)})   # 모르는 단어 -> 0(<unk>)
    def __len__(self):
        return len(self.itos)

class Field:
    def __init__(self, sequential=True, lower=True, fix_length=None, batch_first=False):
        self.sequential = sequential
        self.fix_length = fix_length
        self.batch_first = batch_first
    def build_vocab(self, dataset, max_size=None, min_freq=1, vectors=None):
        if self.sequential:
            self.vocab = Vocab(collections.Counter(w for ex in dataset for w in ex.text), max_size, min_freq)
        else:
            self.vocab = Vocab(collections.Counter(ex.label for ex in dataset), specials=('<unk>',))

class Dataset(list):
    @property
    def examples(self):
        return self
    def split(self, split_ratio=0.8, random_state=None):
        ex = self[:]
        random.Random(0).shuffle(ex)
        n = int(len(ex) * split_ratio)
        return Dataset(ex[:n]), Dataset(ex[n:])

def IMDB_splits(text_field, label_field, n_train=10000, n_test=5000, seed=0):
    """datasets.IMDB.splits() 대체. 처음 실행할 때 IMDB(약 84MB)를 받아 080289/chap07/data에 저장"""
    if not os.path.exists(TAR):
        print('IMDB 데이터 다운로드 중 (약 84MB, 처음 한 번만)...')
        urllib.request.urlretrieve(URL, TAR)
    print('IMDB 데이터 읽는 중...')
    pat = re.compile(r'aclImdb/(train|test)/(pos|neg)/[^/]+\.txt$')
    train, test = [], []
    with tarfile.open(TAR, 'r:gz') as tf:
        for m in tf:
            mm = pat.match(m.name)
            if mm:
                text = tf.extractfile(m).read().decode('utf-8')
                (train if mm.group(1) == 'train' else test).append((text, mm.group(2)))
    rnd = random.Random(seed)
    rnd.shuffle(train)
    rnd.shuffle(test)
    mk = lambda rows: Dataset(SimpleNamespace(text=tokenize(t), label=l) for t, l in rows)
    return mk(train[:n_train]), mk(test[:n_test])

class BucketIterator:
    def __init__(self, dataset, batch_size, text_field, label_field, device, shuffle=True):
        self.dataset, self.bs, self.T, self.L = dataset, batch_size, text_field, label_field
        self.device, self.shuffle = device, shuffle
    def __len__(self):
        return (len(self.dataset) + self.bs - 1) // self.bs
    def __iter__(self):
        idx = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(idx)
        pad = self.T.vocab.stoi['<pad>']
        for s in range(0, len(idx), self.bs):
            exs = [self.dataset[i] for i in idx[s:s + self.bs]]
            seqs = [[self.T.vocab.stoi[w] for w in ex.text] for ex in exs]
            L = self.T.fix_length or max(len(q) for q in seqs)
            seqs = [(q + [pad] * L)[:L] for q in seqs]
            text = torch.tensor(seqs, dtype=torch.long)
            if not self.T.batch_first:
                text = text.t().contiguous()          # (단어 수, 배치)
            label = torch.tensor([self.L.vocab.stoi[ex.label] for ex in exs], dtype=torch.long)
            yield SimpleNamespace(text=text.to(self.device), label=label.to(self.device))
    @classmethod
    def splits(cls, datasets, batch_size, device, text_field, label_field):
        return tuple(cls(d, batch_size, text_field, label_field, device, shuffle=(i == 0))
                     for i, d in enumerate(datasets))