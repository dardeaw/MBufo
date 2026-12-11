#!/usr/bin/env python3
"""Realistic disk eviction policy comparison: LRU vs MRU vs cost-aware."""

from collections import OrderedDict
import random

class LRUCache:
    def __init__(self, capacity_bytes):
        self.capacity = capacity_bytes
        self.cache = OrderedDict()  # key -> {size, last_access}
        self.total_size = 0
    
    def get(self, key):
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        self.cache[key]['last_access'] += 1
        return True
    
    def put(self, key, size):
        if key in self.cache:
            self.total_size -= self.cache[key]['size']
        
        while self.total_size + size > self.capacity and self.cache:
            _, evicted = self.cache.popitem(last=False)
            self.total_size -= evicted['size']
        
        self.cache[key] = {'size': size, 'last_access': 0}
        self.total_size += size

class MRUCache:
    """Most Recently Used - evicts the most recently used item."""
    def __init__(self, capacity_bytes):
        self.capacity = capacity_bytes
        self.cache = OrderedDict()
        self.total_size = 0
    
    def get(self, key):
        if key not in self.cache:
            return None
        # Don't move to end - keep position (MRU stays at front)
        self.cache[key]['last_access'] += 1
        return True
    
    def put(self, key, size):
        if key in self.cache:
            self.total_size -= self.cache[key]['size']
        
        while self.total_size + size > self.capacity and self.cache:
            # Evict first item (most recently used)
            _, evicted = self.cache.popitem(last=False)
            self.total_size -= evicted['size']
        
        self.cache[key] = {'size': size, 'last_access': 0}
        self.total_size += size

class CostAwareCache:
    """Cost-aware: prefer evicting items with low access frequency and small size."""
    def __init__(self, capacity_bytes):
        self.capacity = capacity_bytes
        self.items = {}  # key -> {size, access_count, last_access_time}
        self.total_size = 0
        self.time = 0
    
    def get(self, key):
        if key not in self.items:
            return None
        self.items[key]['access_count'] += 1
        self.items[key]['last_access_time'] = self.time
        return True
    
    def put(self, key, size):
        if key in self.items:
            self.total_size -= self.items[key]['size']
        
        while self.total_size + size > self.capacity and self.items:
            # Find victim: lowest score (frequency / recency * size)
            victims = sorted(self.items.keys(), 
                           key=lambda k: self._score(k))
            del self.items[victims[0]]
            self.total_size -= self.items[victims[0]]['size'] if False else 0
        
        # Recalculate total after eviction
        self.total_size = sum(item['size'] for item in self.items.values())
        
        self.items[key] = {'size': size, 'access_count': 0, 'last_access_time': self.time}
        self.total_size += size
    
    def _score(self, key):
        item = self.items[key]
        # Higher score = better candidate to keep
        # Lower score = better candidate to evict
        freq_score = item['access_count']
        recency_score = -abs(self.time - item['last_access_time'])
        size_penalty = -item['size'] / 1000.0  # Smaller items preferred for eviction
        
        return freq_score + recency_score + size_penalty

def scenario_mixed_workload():
    print("=== Scenario: Mixed Workload (realistic multi-turn conversations) ===")
    
    capacity = 50_000_000  # 50MB budget
    lru = LRUCache(capacity)
    mru = MRUCache(capacity)
    cost_aware = CostAwareCache(capacity)
    
    hits_lru = misses_lru = 0
    hits_mru = misses_mru = 0
    hits_ca = misses_ca = 0
    
    # Simulate realistic workload:
    # - 10 long conversations (growing over time)
    # - 20 short one-off queries
    # - Random access patterns with some locality
    
    conversation_ids = [f"conv_{i}" for i in range(10)]
    query_sizes = [random.randint(500_000, 2_000_000) for _ in range(20)]
    
    # Phase 1: Create initial checkpoints
    for cid in conversation_ids:
        size = random.randint(2_000_000, 5_000_000)
        lru.put(cid, size)
        mru.put(cid, size)
        cost_aware.put(cid, size)
    
    # Phase 2: Simulate mixed access with growth
    for step in range(100):
        cost_aware.time = step
        
        # 70% chance: access existing conversation (with growth)
        if random.random() < 0.7:
            cid = random.choice(conversation_ids)
            size = random.randint(1_000_000, 3_000_000)
            
            val = lru.get(cid)
            if val is not None:
                hits_lru += 1
            else:
                misses_lru += 1
                lru.put(cid, size)
            
            val = mru.get(cid)
            if val is not None:
                hits_mru += 1
            else:
                misses_mru += 1
                mru.put(cid, size)
            
            val = cost_aware.get(cid)
            if val is not None:
                hits_ca += 1
            else:
                misses_ca += 1
                cost_aware.put(cid, size)
        
        # 30% chance: new short query
        else:
            qid = f"query_{step}"
            size = random.choice(query_sizes)
            
            val = lru.get(qid)
            if val is not None:
                hits_lru += 1
            else:
                misses_lru += 1
                lru.put(qid, size)
            
            val = mru.get(qid)
            if val is not None:
                hits_mru += 1
            else:
                misses_mru += 1
                mru.put(qid, size)
            
            val = cost_aware.get(qid)
            if val is not None:
                hits_ca += 1
            else:
                misses_ca += 1
                cost_aware.put(qid, size)
    
    total_lru = hits_lru + misses_lru
    total_mru = hits_mru + misses_mru
    total_ca = hits_ca + misses_ca
    
    print(f"LRU hit rate: {hits_lru}/{total_lru} ({100*hits_lru/total_lru:.1f}%)")
    print(f"MRU hit rate: {hits_mru}/{total_mru} ({100*hits_mru/total_mru:.1f}%)")
    print(f"Cost-aware hit rate: {hits_ca}/{total_ca} ({100*hits_ca/total_ca:.1f}%)")

if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    
    print("Disk Eviction Policy Comparison (Realistic Simulation)")
    print("=====================================================\n")
    
    scenario_mixed_workload()