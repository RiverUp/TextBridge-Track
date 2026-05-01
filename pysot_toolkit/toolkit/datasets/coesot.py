import json
import os

from tqdm import tqdm

from .dataset import Dataset
from .video import Video

class CoeSotVideo(Video):
    def __init__(self, name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img=False):
        super(CoeSotVideo, self).__init__(name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
        self.load_img = load_img

class CoeSotDataset(Dataset):
    def __init__(self, name, dataset_root, load_img=False):
        super(CoeSotDataset, self).__init__(name, dataset_root)
        self.videos = {}
        img_folders_path = os.path.join(dataset_root, 'testing_subset')
        # 获取路径下的所有条目
        if 'disturb' in name:
            # 获取event_disturb序列
            event_disturb_path = os.path.join(img_folders_path, 'event_disturb.txt')
            subdirectories = []
            if os.path.exists(event_disturb_path):
                with open(event_disturb_path, 'r') as f:
                    # 读取每行，去掉结尾的换行符，并去掉可能的文件扩展名
                    subdirectories = [os.path.splitext(line.strip())[0] for line in f.readlines()]
            else:
                print(f"警告：{event_disturb_path} 文件不存在，无法获取序列列表。")
        else:
            subdirectories = [d for d in os.listdir(img_folders_path) if os.path.isdir(os.path.join(img_folders_path, d))]


        
        for subdirectory in subdirectories:
            # subdirectory = 'dvSave-2021_12_21_12_42_16'
            # print(subdirectory)
            rgb_video_dir = os.path.join(img_folders_path, subdirectory, f'{subdirectory}_aps')
            event_video_dir = os.path.join(img_folders_path, subdirectory, f'{subdirectory}_subevent1')
            rgb_img_names = [f for f in os.listdir(rgb_video_dir)]
            rgb_img_names.sort()
            event_img_names = [f for f in os.listdir(event_video_dir)]
            event_img_names.sort()
            
            # if os.path.exists(os.path.join(img_folders_path, subdirectory, "start_end_index.txt")):
            #     with open(os.path.join(img_folders_path, subdirectory, "start_end_index.txt"), 'r') as f:
            #         line = f.readline().strip().split(',')
            #         start_index = int(line[0])
            #         end_index = int(line[1])
            # else:
            with open(os.path.join(img_folders_path, subdirectory, "absent.txt"), 'r') as f:
                absent = f.readlines()
                absent = [int(x.strip()) for x in absent]
                
            with open(os.path.join(img_folders_path, subdirectory, "groundtruth.txt"), 'r') as f:
                lines = f.readlines()
                gt_rect = [list(map(float, x.strip().split(','))) for x in lines]

            if 'dismiss' in name:
                event_img_names = event_img_names[1:]
                rgb_img_names = rgb_img_names[1:]
                absent = absent[1:]
                gt_rect = gt_rect[1:]

            first_one_index = absent.index(1)
            start_index = 1 + first_one_index
            end_index = len(rgb_img_names)
            rgb_img_names = rgb_img_names[start_index-1:end_index]
            event_img_names = event_img_names[start_index-1:end_index]
            
            gt_rect = gt_rect[start_index-1:end_index]
            init_rect = gt_rect[0]
            attr = None
            video = CoeSotVideo(subdirectory, dataset_root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
            self.videos[subdirectory] = video