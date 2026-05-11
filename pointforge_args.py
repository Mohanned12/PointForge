# PointForge Arguments Configuration
import argparse

class PointForgeArgs:
    def __init__(self, stage='pretrain'):
        self._parser = argparse.ArgumentParser(description='PointForge Arguments')
        self.add_common_args()
        if stage == 'pretrain':
            self.add_pretrain_args()
        else:
            self.add_inversion_args()

    def add_common_args(self):
        self._parser.add_argument('--dataset', type=str, default='CRN')
        self._parser.add_argument('--dataset_path', type=str, required=True)
        self._parser.add_argument('--class_choice', type=str, default=['chair'], nargs='+', help='List of classes')
        self._parser.add_argument('--gpu', type=str, default='0')
        self._parser.add_argument('--batch_size', type=int, default=32)
        self._parser.add_argument('--workers', type=int, default=4)

    def add_pretrain_args(self):
        self._parser.add_argument('--epochs', type=int, default=2000)
        self._parser.add_argument('--lr', type=float, default=1e-4)
        self._parser.add_argument('--ckpt_path', type=str, default='./checkpoints')
        self._parser.add_argument('--FPD_path', type=str, default='')
        self._parser.add_argument('--split', type=str, default='train')
        self._parser.add_argument('--knn_loss', type=bool, default=True)
        self._parser.add_argument('--knn_scalar', type=float, default=0.2)
        self._parser.add_argument('--augment', type=bool, default=False)
        self._parser.add_argument('--augment_jitter', type=float, default=0.02)

    def add_inversion_args(self):
        self._parser.add_argument('--ckpt_load', type=str, required=True)
        self._parser.add_argument('--inversion_mode', type=str, default='completion')
        self._parser.add_argument('--progressive_complete', action='store_true', default=False)
        self._parser.add_argument('--iterations', type=int, nargs='+', default=[200, 200, 200, 200])

    def parse(self):
        return self._parser.parse_args()
