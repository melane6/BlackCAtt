import logging

import numpy as np
from art.attacks.evasion import RobustDPatch

from causal_attack.extraction import ExtractionType
from causal_attack.model import wrapper_pytorch_art, yolo_result_to_pred
from causal_attack.meta.greedy import greedy_attack
from causal_attack.meta.mog import mog_attack
from causal_attack.meta.parallel_flip import prfa_attack
from causal_attack.meta.sparse_rs import sparse_rs_attack
from causal_attack.meta.square_attack import square_attack_l2


class Baselines:
    """
    Implementation of different baselines for causal attacks.

    This will include other black box attacks like SimBA, Square attack
    """

    def __init__(self, extraction_type: ExtractionType):
        self.extraction_type = extraction_type
        self.model = None
        self.target_bbox = None
        self.exp = None
        self.targets = None

    def setup(self, model, model_name, target_bbox, **kwargs):
        if self.model is None:
            self.model = model
            self.target_bbox = target_bbox

        # wrappers for estimator
        if (self.extraction_type == ExtractionType.ROBUSTDPATCH or self.extraction_type == ExtractionType.SQUARE
                or self.extraction_type == ExtractionType.PARALLELFLIP or self.extraction_type == ExtractionType.SPARSE_RS
                or self.extraction_type == ExtractionType.GREEDY or self.extraction_type == ExtractionType.MIXTURE_GAUSSIAN):
            # estimator
            detector = wrapper_pytorch_art(model, model_name)
            self.model = detector

        self.row = kwargs.get("row", None)
        self.resp_map = kwargs.get("resp_map", None)

    def attack(self, images, labels, target=None, use_responsibility=False, loss_type="margin_loss", epsilon=0.05):
        if self.extraction_type == ExtractionType.ROBUSTDPATCH:
            return self.robustdpatch_attack(images, labels)

        elif self.extraction_type == ExtractionType.SQUARE:
            if use_responsibility:
                return self.square_attack(images, target, loss_type=loss_type, resp_map=self.resp_map, row=self.row,
                                          epsilon=epsilon)
            else:
                return self.square_attack(images, target, loss_type=loss_type, epsilon=epsilon)

        elif self.extraction_type == ExtractionType.PARALLELFLIP:
            if use_responsibility:
                return self.prfa_attack(images, target, loss_type=loss_type, resp_map=self.resp_map, row=self.row,
                                        epsilon=epsilon)
            else:
                return self.prfa_attack(images, target, loss_type=loss_type, epsilon=epsilon)

        elif self.extraction_type == ExtractionType.SPARSE_RS:
            if use_responsibility:
                return self.sparse_rs_attack(images, target, loss_type=loss_type, resp_map=self.resp_map, row=self.row,
                                             epsilon=epsilon)
            else:
                return self.sparse_rs_attack(images, target, loss_type=loss_type, epsilon=epsilon)

        elif self.extraction_type == ExtractionType.GREEDY:
            return self.greedy_attack(images, target, loss_type=loss_type, resp_map=self.resp_map, row=self.row,
                                      epsilon=epsilon)

        elif self.extraction_type == ExtractionType.MIXTURE_GAUSSIAN:
            return self.mog_attack(images, target, loss_type=loss_type, resp_map=self.resp_map, row=self.row,
                                   epsilon=epsilon)

        else:
            raise NotImplementedError(f"Extraction type {self.extraction_type} not implemented.")

    def square_attack(self, images, target, loss_type="margin_loss", **kwargs):
        logging.info("Performing Square attack...")
        print(images.shape)

        # create the adv to minimise detections overall loss
        # attack = SquareAttack(estimator=self.model, norm=2,
        #                       max_iter=10, eps=0.3, p_init=0.8,
        #                       verbose=True, loss=self.model.compute_loss,
        #                       adv_criterion=self.model.criterion)
        # attack = ProjectedGradientDescent(estimator=self.model, eps=4/12, eps_step=0.007, norm=2, max_iter=50, batch_size=128, verbose=True)
        # adversarial_images = attack.generate(x=images)
        # return adversarial_images

        y = self.model.predict(images[0, :, :, :])
        y = yolo_result_to_pred(y, None, type="dict")
        print(images.shape)
        # reshape images to (channels, batch_size, height, width)
        images = np.transpose(images, (0, 3, 1, 2))
        print(images.shape)
        # images = np.array(images, dtype=np.float32)

        if y is None or y == [{}]:
            return None, None

        x_best, metadata = square_attack_l2(self.model, images, y, 0,
                                            eps=kwargs.get("epsilon"),  # Max perturbation (L2 norm)
                                            n_iters=3500,  # Number of queries
                                            p_init=0.05,  # Initial size of the squares
                                            targeted=True,  # True for "Add Box", False for "Remove Box"
                                            loss_type=loss_type,
                                            resp_map=kwargs.get("resp_map", None),
                                            row=kwargs.get("row", None),
                                            exps=self.exp,
                                            targets=self.targets
                                            )
        return x_best, metadata

    def prfa_attack(self, images, target, loss_type="margin_loss", **kwargs):
        logging.info("Performing PRFA attack...")
        print(images.shape)
        y = self.model.predict(images[0, :, :, :])
        y = yolo_result_to_pred(y, None, type="dict")
        print(images.shape)
        # reshape images to (channels, batch_size, height, width)
        images = np.transpose(images, (0, 3, 1, 2))
        print(images.shape)
        if y is None or y == [{}] or y == []:
            return None, None

        x_best, metadata = prfa_attack(self.model, images, y, 0,
                                       eps=kwargs.get("epsilon"),  # Max perturbation (L2 norm)
                                       n_iters=3500,  # Number of queries
                                       p_init=0.05,  # Initial size of the squares
                                       targeted=True,  # True for "Add Box", False for "Remove Box"
                                       loss_type=loss_type,
                                       resp_map=kwargs.get("resp_map", None),
                                       row=kwargs.get("row", None),
                                       exps=self.exp,
                                       targets=self.targets
                                       )
        return x_best, metadata

    def robustdpatch_attack(self, images, labels):
        logging.info("Performing RobjustDPatch attack...")

        attack = RobustDPatch(estimator=self.model,
                              patch_shape=(10, 10, 3),
                              patch_location=(0, 0),  # random location
                              crop_range=(0, 0),
                              verbose=True,
                              targeted=False, )
        adv_img = attack.generate(x=images)
        return adv_img

    def sparse_rs_attack(self, images, target, loss_type="margin_loss", **kwargs):
        logging.info("Performing Sparse Random Search attack...")
        # print(images.shape)
        if type(images) is np.ndarray and images.shape[0] == 1:  # single image
            y = self.model.predict(images[0, :, :, :])
            y = yolo_result_to_pred(y, None, type="dict")
        else:
            y = self.model.predict(images)
            y = [yolo_result_to_pred(pred, None, type="dict") for pred in y]

        print(f"Predictions: {y}")
        # reshape images to (channels, batch_size, height, width)
        if type(images) is np.ndarray and images.shape[0] == 1:  # single image
            images = np.transpose(images, (0, 3, 1, 2))
        else:
            # list of images [np.array(H, W, C)] -> [np.array(C, H, W)]
            images = [np.transpose(img, (2, 0, 1)) for img in images]
            print(images[0].shape)

        if y is None or y == [{}] or y == []:
            return None, None

        x_best, metadata = sparse_rs_attack(self.model, images, y, 0,
                                            eps=kwargs.get("epsilon"),  # Max perturbation (L2 norm)
                                            n_iters=3500,  # Number of queries
                                            p_init=0.05,  # Initial size of the squares
                                            targeted=True,  # True for "Add Box", False for "Remove Box"
                                            loss_type=loss_type,
                                            resp_map=kwargs.get("resp_map", None),
                                            row=kwargs.get("row", None),
                                            exps=self.exp,
                                            targets=self.targets
                                            )
        return x_best, metadata

    def greedy_attack(self, images, target, loss_type="margin_loss", **kwargs):
        logging.info("Performing Greedy attack...")
        print(images.shape)

        y = self.model.predict(images[0, :, :, :])
        y = yolo_result_to_pred(y, None, type="dict")

        print(images.shape)
        # reshape images to (channels, batch_size, height, width)
        images = np.transpose(images, (0, 3, 1, 2))
        print(images.shape)

        if y is None or y == [{}] or y == []:
            return None, None

        x_best, metadata = greedy_attack(self.model, images, y, 0,
                                         eps=kwargs.get("epsilon"),  # Max perturbation (L2 norm)
                                         n_iters=3500,  # Number of queries
                                         p_init=0.05,  # Initial size of the squares
                                         targeted=True,  # True for "Add Box", False for "Remove Box"
                                         loss_type=loss_type,
                                         resp_map=kwargs.get("resp_map", None),
                                         row=kwargs.get("row", None),
                                         exps=self.exp,
                                         targets=self.targets
                                         )
        return x_best, metadata

    def mog_attack(self, images, target, loss_type, resp_map, row, epsilon):
        logging.info("Performing MoG attack...")
        print(images.shape)

        y = self.model.predict(images[0, :, :, :])
        y = yolo_result_to_pred(y, None, type="dict")

        print(images.shape)
        # reshape images to (channels, batch_size, height, width)
        images = np.transpose(images, (0, 3, 1, 2))
        print(images.shape)

        if y is None or y == [{}] or y == []:
            return None, None

        x_best, metadata = mog_attack(self.model, images, y, 0,
                                      eps=epsilon,  # Max perturbation (L2 norm)
                                      n_iters=1000,  # Number of queries
                                      p_init=0.05,  # Initial size of the squares
                                      targeted=True,  # True for "Add Box", False for "Remove Box"
                                      loss_type=loss_type,
                                      resp_map=resp_map,
                                      row=row,
                                      exps=self.exp,
                                      targets=self.targets
                                      )
        return x_best, metadata
