import numpy as np
import torch
from torch.utils.data import Dataset


class ReplayMemory(Dataset):
    """Buffer to store environment transitions."""
    def __init__(self, state_dim, action_dim, capacity, device):
        self.capacity = int(capacity)
        self.device = device

        self.states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
        self.actions = np.empty((self.capacity, int(action_dim)), dtype=np.float32)
        self.rewards = np.empty((self.capacity, 1), dtype=np.float32)
        self.next_states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
        self.masks = np.empty((self.capacity, 1), dtype=np.float32)
        self.done = np.empty((self.capacity, 1), dtype=np.float32)
        self.idx = 0
        self.full = False

    def append(self, state, action, reward, next_state, mask,done=None):

        np.copyto(self.states[self.idx], state)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_states[self.idx], next_state)
        np.copyto(self.masks[self.idx], mask)
        if not done == None:
            np.copyto(self.done[self.idx], done)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0
        if self.full:
            print(self.full)
    def sample(self, batch_size):
        #np.random.seed(None)
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=batch_size
        )

        states = torch.as_tensor(self.states[idxs], device=self.device)
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_states = torch.as_tensor(self.next_states[idxs], device=self.device)
        masks = torch.as_tensor(self.masks[idxs], device=self.device)

        return states, actions, rewards, next_states, masks
        
    def __getitem__(self, idxs):
        if isinstance(idxs, int):
            if idxs < 0 or idxs >= self.capacity or (not self.full and idxs >= self.idx):
                raise IndexError("Index out of range")
            return [self.states[idxs], self.actions[idxs], self.rewards[idxs], self.next_states[idxs], self.masks[idxs], self.done[idxs]]
        elif isinstance(idxs, slice):
            start, stop, step = idxs.indices(self.capacity)
            if not self.full:
                stop = min(stop, self.idx)
            return [self.states[start:stop:step], self.actions[start:stop:step], self.rewards[start:stop:step], self.next_states[start:stop:step], self.masks[start:stop:step], self.done[start:stop:step]]
        else:
            raise TypeError("Invalid index type")

    def __len__(self):
        return self.idx

class DiffusionMemory(Dataset):
    """Buffer to store best actions."""
    def __init__(self, state_dim, action_dim, capacity, device):
        self.capacity = int(capacity)
        self.device = device

        self.states = np.empty((self.capacity, int(state_dim)), dtype=np.float32)
        self.best_actions = np.empty((self.capacity, int(action_dim)), dtype=np.float32)
        self.done = np.empty((self.capacity, 1), dtype=np.float32)

        self.idx = 0
        self.full = False

    def append(self, state, action,done=None):

        np.copyto(self.states[self.idx], state)
        np.copyto(self.best_actions[self.idx], action)
        if not done == None:
            np.copyto(self.done[self.idx], done)
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size):
        np.random.seed(None)
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=batch_size
        )

        states = torch.as_tensor(self.states[idxs], device=self.device)
        best_actions = torch.as_tensor(self.best_actions[idxs], device=self.device)

        best_actions.requires_grad_(True)

        return states, best_actions, idxs

    def replace(self, idxs, best_actions):
        np.copyto(self.best_actions[idxs], best_actions)

    def __getitem__(self, idxs):
        if isinstance(idxs, int):
            if idxs < 0 or idxs >= self.capacity or (not self.full and idxs >= self.idx):
                raise IndexError("Index out of range")
            return [self.states[idxs], self.best_actions[idxs],idxs]
        elif isinstance(idxs, slice):
            start, stop, step = idxs.indices(self.capacity)
            if not self.full:
                stop = min(stop, self.idx)
            return [self.states[start:stop:step], self.best_actions[start:stop:step], idxs]
        else:
            raise TypeError("Invalid index type")
    def __len__(self):
        return self.idx

def create_sample_indices(
        episode_ends:np.ndarray, sequence_length:int,
        pad_before: int=0, pad_after: int=0):
    indices = list()
    for i in range(len(episode_ends)):
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i-1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx
        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        # range stops one idx before end
        for idx in range(min_start, max_start+1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx+sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx+start_idx)
            end_offset = (idx+sequence_length+start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            indices.append([
                buffer_start_idx, buffer_end_idx,
                sample_start_idx, sample_end_idx])
    indices = np.array(indices)
    return indices


def sample_sequence(train_data, sequence_length,
                    buffer_start_idx, buffer_end_idx,
                    sample_start_idx, sample_end_idx):
    result = dict()
    for key, input_arr in train_data.items():
        sample = input_arr[buffer_start_idx:buffer_end_idx]
        data = sample
        if len(sample) == 0:
            print(buffer_start_idx)
            print(buffer_end_idx)
            raise ValueError(f"Sample for key {key} is empty. Please check buffer indices.")
        if (sample_start_idx > 0) or (sample_end_idx < sequence_length):
            data = np.zeros(
                shape=(sequence_length,) + input_arr.shape[1:],
                dtype=input_arr.dtype)
            if sample_start_idx > 0:
                #print(sample[0].shape)
                data[:sample_start_idx] = sample[0]
            if sample_end_idx < sequence_length:
                data[sample_end_idx:] = sample[-1]
            data[sample_start_idx:sample_end_idx] = sample
        result[key] = data
    return result

def get_data_stats(data):
    # data がリストの場合は NumPy 配列に変換
    if isinstance(data, list):
        data = np.array(data)
    
    # reshape メソッドを使用してデータの形状を変更
    data = data.reshape(-1, data.shape[-1])
    
    stats = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }
    return stats

def normalize_data(data, stats):
    # nomalize to [0,1]
    denominator = stats['max'] - stats['min']
    safe_denominator = np.where(denominator == 0, np.nan, denominator)

    # 正規化計算
    ndata = (data - stats['min']) / safe_denominator

    # NaNを適切に処理
    ndata = np.nan_to_num(ndata, nan=0.0)
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    #print(ndata)
    return ndata

def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'] - stats['min']) + stats['min']
    return data
class CrowdeSimDataset(torch.utils.data.Dataset):
    def __init__(self, memory,
                 pred_horizon, obs_horizon, action_horizon):

        # read from zarr dataset
        n = len(memory)

        obs = np.array([(entry[0]) for entry in memory])

        next_obs = np.array([(entry[3]) for entry in memory])
        # All demonstration episodes are concatinated in the first dimension N
        train_data = {
            # (N, action_dim)
            'action': np.vstack([entry[1] for entry in memory]),
            # (N, obs_dim)
            'state': obs,
            'reward': [entry[2] for entry in memory],
            'next_state':next_obs,
            'mask':[entry[4]for entry in memory]
        }
        #print("action:",train_data['action'].shape)
        #print("obs:",train_data['obs'].shape)
        # Marks one-past the last index for each episode
        episode_ends = []
        for i,data in enumerate(np.vstack([entry[5] for entry in memory])):
            if data == True:
                #print(i)
                episode_ends.append(i)
        episode_ends = np.array(episode_ends)
        #print("episode_ends.shape",episode_ends.shape)
        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=pred_horizon,
            # add padding such that each timestep in the dataset are seen
            pad_before=obs_horizon-1,
            pad_after=action_horizon-1)
        #print(indices[0])
        # compute statistics and normalized data to [-1,1]
        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon

    def __len__(self):
        # all possible segments of the dataset
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, \
            sample_start_idx, sample_end_idx = self.indices[idx]

        # get nomralized data using these indices
        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx
        )
        
        # discard unused observations
        nsample['state'] = nsample['state'][:self.obs_horizon,:]
        nsample['next_state'] = nsample['next_state'][:self.obs_horizon,:]
        return nsample

class DiffusionDataset(torch.utils.data.Dataset):
    def __init__(self, memory,
                 pred_horizon, obs_horizon, action_horizon):

        # read from zarr dataset
        n = len(memory)
        
        obs = np.array([(entry[0]) for entry in memory])
        # All demonstration episodes are concatinated in the first dimension N
        train_data = {
            # (N, action_dim)
            'action': np.vstack([entry[1] for entry in memory]),
            # (N, obs_dim)
            'state': obs,
        }
        #print("action:",train_data['action'].shape)
        #print("obs:",train_data['obs'].shape)
        # Marks one-past the last index for each episode
        episode_ends = []
        for i,data in enumerate(np.vstack([entry[2] for entry in memory])):
            if data == True:
                #print(i)
                episode_ends.append(i)
        episode_ends = np.array(episode_ends)
        #print("episode_ends.shape",episode_ends.shape)
        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=pred_horizon,
            # add padding such that each timestep in the dataset are seen
            pad_before=obs_horizon-1,
            pad_after=action_horizon-1)
        #print(indices[0])
        # compute statistics and normalized data to [-1,1]
        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon

    def __len__(self):
        # all possible segments of the dataset
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, \
            sample_start_idx, sample_end_idx = self.indices[idx]

        # get nomralized data using these indices
        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx
        )
        
        # discard unused observations
        nsample['state'] = nsample['state'][:self.obs_horizon,:]
        return  nsample
    def sample(self, batch_size):
        np.random.seed(None)
        # get the start/end indices for this datapoint
        random_indices = np.random.choice(len(self), size=batch_size, replace=False)
        
        # ランダムに選ばれたインデックスに対応するデータを取得
        batch_data = [self[idx] for idx in random_indices]

        # 辞書型で返す
        states_np = np.array([item['state'] for item in batch_data], dtype=np.float32)
        actions_np = np.array([item['action'] for item in batch_data], dtype=np.float32)
    
        states = torch.tensor(states_np, dtype=torch.float32)
        actions = torch.tensor(actions_np, dtype=torch.float32)
        return random_indices, {'state': states, 'action': actions}
        
    def replace(self, random_indices, best_actions):
        # 新しいアクションで置き換える
        for i, idx in enumerate(random_indices):
            self[idx]['action'] = best_actions