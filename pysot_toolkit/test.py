import argparse
import os
import sys

import cv2
import numpy as np
import torch

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

from pysot_toolkit.bbox import get_axis_aligned_bbox
from pysot_toolkit.toolkit.datasets import DatasetFactory
from pysot_toolkit.trackers.net_wrappers import NetWithBackbone
from pysot_toolkit.trackers.tracker import Tracker


DATASET_PATHS = {
    'VisEvent': '/mnt/data3/DATA/event/VisEvent/',
    'CoeSOT': '/mnt/data3/DATA/event/CoeSOT/',
    'FELT': '/mnt/data3/DATA/event/FELT/',
}
NET_PATH = 'checkpoints/COESOT/textbridge.pth.tar'


def parse_args():
    parser = argparse.ArgumentParser(description='TextBridge-Track testing')
    parser.add_argument('--dataset', type=str, required=True, choices=DATASET_PATHS.keys())
    parser.add_argument('--video', default='', type=str, help='test one video only')
    parser.add_argument('--vis', action='store_true', help='visualize tracking result')
    parser.add_argument('--name', default='', type=str, help='result folder name')
    return parser.parse_args()


def build_tracker():
    net = NetWithBackbone(net_path=NET_PATH, use_gpu=True)
    return Tracker(
        name='transt',
        net=net,
        window_penalty=0.49,
        exemplar_size=128,
        instance_size=256,
    )


def save_results(dataset_name, model_name, video_name, pred_bboxes):
    model_path = os.path.join('results', dataset_name, model_name)
    os.makedirs(model_path, exist_ok=True)

    result_path = os.path.join(model_path, '{}.txt'.format(video_name))
    with open(result_path, 'w') as f:
        for bbox in pred_bboxes:
            f.write(','.join([str(x) for x in bbox]) + '\n')


def draw_result(video_name, frame_id, rgb_img, gt_bbox, pred_bbox):
    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    gt_bbox = list(map(int, gt_bbox))
    pred_bbox = list(map(int, pred_bbox))

    cv2.rectangle(
        rgb_img,
        (gt_bbox[0], gt_bbox[1]),
        (gt_bbox[0] + gt_bbox[2], gt_bbox[1] + gt_bbox[3]),
        (0, 255, 0),
        3,
    )
    cv2.rectangle(
        rgb_img,
        (pred_bbox[0], pred_bbox[1]),
        (pred_bbox[0] + pred_bbox[2], pred_bbox[1] + pred_bbox[3]),
        (0, 255, 255),
        3,
    )
    cv2.putText(rgb_img, str(frame_id), (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow(video_name, rgb_img)
    cv2.waitKey(1)


def track_video(tracker, video, visualize=False):
    toc = 0
    pred_bboxes = []

    for frame_id, (rgb_img, event_img, gt_bbox) in enumerate(video):
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        event_img = cv2.cvtColor(event_img, cv2.COLOR_BGR2RGB)

        tic = cv2.getTickCount()
        if frame_id == 0:
            cx, cy, w, h = get_axis_aligned_bbox(np.array(gt_bbox))
            pred_bbox = [cx - w / 2, cy - h / 2, w, h]
            tracker.initialize(rgb_img, event_img, {'init_bbox': pred_bbox})
        else:
            outputs = tracker.track(rgb_img, event_img)
            pred_bbox = outputs['target_bbox']

        toc += cv2.getTickCount() - tic
        pred_bboxes.append(pred_bbox)

        if visualize and frame_id > 0:
            draw_result(video.name, frame_id, rgb_img, gt_bbox, pred_bbox)

    return pred_bboxes, toc / cv2.getTickFrequency()


def main():
    args = parse_args()
    torch.set_num_threads(1)

    dataset = DatasetFactory.create_dataset(
        name=args.dataset,
        dataset_root=DATASET_PATHS[args.dataset],
        load_img=False,
    )
    tracker = build_tracker()

    model_name = args.name or os.path.basename(NET_PATH).replace('.pth.tar', '')
    speeds = []

    for video_idx, video in enumerate(dataset):
        if args.video and video.name != args.video:
            continue

        pred_bboxes, elapsed = track_video(tracker, video, args.vis)
        save_results(args.dataset, model_name, video.name, pred_bboxes)

        speed = (len(pred_bboxes) - 1) / elapsed if elapsed > 0 else 0
        speeds.append(speed)
        print('({:3d}) Video: {:12s} Time: {:5.1f}s Speed: {:3.1f}fps'.format(
            video_idx + 1, video.name, elapsed, speed
        ))

    if speeds:
        print('{:s} mean speed: {:3.1f}fps'.format(model_name, np.mean(speeds)))


if __name__ == '__main__':
    main()
