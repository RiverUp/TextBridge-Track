import json
import os

from tqdm import tqdm

from .dataset import Dataset
from .video import Video


class BirdSAIVideo(Video):
    """
    Args:
        name: video name
        root: dataset root
        video_dir: video directory
        init_rect: init rectangle
        img_names: image names
        gt_rect: groundtruth rectangle
        attr: attribute of video
    """
    def __init__(self, name, root, video_dir, init_rect, img_names,
            gt_rect, attr, load_img=False):
        super(BirdSAIVideo, self).__init__(name, root, video_dir,
                init_rect, img_names, gt_rect, attr, load_img)

    # def load_tracker(self, path, tracker_names=None):
    #     """
    #     Args:
    #         path(str): path to result
    #         tracker_name(list): name of tracker
    #     """
    #     if not tracker_names:
    #         tracker_names = [x.split('/')[-1] for x in glob(path)
    #                 if os.path.isdir(x)]
    #     if isinstance(tracker_names, str):
    #         tracker_names = [tracker_names]
    #     # self.pred_trajs = {}
    #     for name in tracker_names:
    #         traj_file = os.path.join(path, name, self.name+'.txt')
    #         if os.path.exists(traj_file):
    #             with open(traj_file, 'r') as f :
    #                 self.pred_trajs[name] = [list(map(float, x.strip().split(',')))
    #                         for x in f.readlines()]
    #             if len(self.pred_trajs[name]) != len(self.gt_traj):
    #                 print(name, len(self.pred_trajs[name]), len(self.gt_traj), self.name)
    #         else:
    #             print("File not exists: ", traj_file)
    #
    #     self.tracker_names = list(self.pred_trajs.keys())
class BirdSAIDataset(Dataset):
    def __init__(self, name, dataset_root, load_img=False):
        super(BirdSAIDataset, self).__init__(name, dataset_root)
        path = os.path.join(dataset_root,
                            'conservation_drones_test_real/TestReal/annotations/tracking/data_split_perfect_test/')
        # 获取路径下的所有条目
        entries = os.listdir(path)
        # 过滤出所有的子文件夹
        subdirectories = [entry for entry in entries if os.path.isdir(os.path.join(path, entry))]
        self.videos = {}
        img_folders_path = os.path.join(dataset_root, 'conservation_drones_test_real/TestReal/images/')
        for video in subdirectories:
            image_folder_name_parts = video.split('_')
            image_folder_name = image_folder_name_parts[0] + '_' + image_folder_name_parts[1]
            image_folder_path = os.path.join(img_folders_path, image_folder_name)
            with open(os.path.join(path, video, 'img_list.txt')) as f:
                image_lines = f.readlines()
                image_names = [line.split(':')[1].strip() for line in image_lines]
            with open(os.path.join(path, video, 'groundtruth_rect.txt')) as f:
                gt_lines = f.readlines()
                gt_rect = [list(map(float, line.strip().split(','))) for line in gt_lines]
            self.videos[video] = BirdSAIVideo(video, image_folder_path, image_folder_path, gt_rect[0], image_names, gt_rect, None)
            self.attr = {}
            self.attr['ALL'] = list(self.videos.keys())



