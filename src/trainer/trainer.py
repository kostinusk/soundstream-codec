from src.loss import (
    d_hinge_loss,
    feat_loss,
    g_hinge_loss,
)
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def __init__(
        self,
        model,
        criterion,
        metrics,
        optimizer,
        lr_scheduler,
        config,
        device,
        dataloaders,
        logger,
        writer,
        epoch_len=None,
        skip_oom=True,
        batch_transforms=None,
        discriminator=None,
        d_optimizer=None,
    ):
        super().__init__(
            model=model,
            criterion=criterion,
            metrics=metrics,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            config=config,
            device=device,
            dataloaders=dataloaders,
            logger=logger,
            writer=writer,
            epoch_len=epoch_len,
            skip_oom=skip_oom,
            batch_transforms=batch_transforms,
        )
        self.discriminator = discriminator
        self.d_optimizer = d_optimizer
        self.lambda_adv = self.config.trainer.lambda_adv
        self.lambda_feat = self.config.trainer.lambda_feat
        self.slow_eval_every = self.config.trainer.slow_eval_every
        self.slow_metrics = {"stoi", "nisqa"}

    def d_forward(self, audio):
        stft_logits, stft_feats = self.discriminator["stft"](audio)
        wave_logits, wave_feats = self.discriminator["wave"](audio)

        all_logits = [stft_logits, wave_logits[0], wave_logits[1], wave_logits[2]]
        all_feats = [
            stft_feats,
            wave_feats[0],
            wave_feats[1],
            wave_feats[2],
        ]
        return all_logits, all_feats

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        real_audio = batch["data_object"].squeeze(1)
        fake_audio = batch["recon"].squeeze(1)

        real_logits, real_feats = self.d_forward(real_audio)
        fake_logits_detached, fake_feats_detached = self.d_forward(fake_audio.detach())
        d_loss = d_hinge_loss(real_logits, fake_logits_detached)

        if self.is_train:
            self.d_optimizer.zero_grad()
            d_loss.backward()
            self.d_optimizer.step()

            self.optimizer.zero_grad()
        fake_logits, fake_feats = self.d_forward(fake_audio)
        real_logits_g, real_feats_g = self.d_forward(real_audio)
        g_adv_loss = g_hinge_loss(fake_logits)
        g_feat_loss = feat_loss(real_feats_g, fake_feats)
        batch["loss"] = (
            batch["loss"] + self.lambda_adv * g_adv_loss + self.lambda_feat * g_feat_loss
        )

        if self.is_train:
            batch["loss"].backward()
            self._clip_grad_norm()
            self.optimizer.step()

        batch["g_adv_loss"] = g_adv_loss
        batch["g_feat_loss"] = g_feat_loss
        batch["d_loss"] = d_loss

        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            if not (
                not self.is_train
                and met.name in self.slow_metrics
                and self._last_epoch % self.slow_eval_every != 0
            ):
                metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            # Log Stuff
            pass
        else:
            # Log Stuff
            pass
