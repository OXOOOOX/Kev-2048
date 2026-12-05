"""Map head capacity experiment labels to the shared workbench publisher."""

from ..training_progress import TrainingProgress


def make_trial_label(arm: str, scale_n: int, train_seed: int) -> str:
    scale_tag = f"{scale_n // 1000}k" if scale_n % 1000 == 0 else str(scale_n)
    return f"{arm} {scale_tag} s{train_seed}"


class HeadCapacityWatch(TrainingProgress):
    """Keep the experiment's call signatures while sharing its event format."""

    def emit_optimizer(self, *, arm, scale_n, train_seed, epoch, epoch_step, steps_in_epoch,
                       epoch_mean_loss, samples_seen_in_epoch, batch_rows, batch_indices, pre_update_logits):
        return super().emit_optimizer(
            trial=make_trial_label(arm, scale_n, train_seed),
            epoch=epoch, optimizer_step=epoch_step, steps=steps_in_epoch,
            mean_training_loss=epoch_mean_loss, samples_seen=samples_seen_in_epoch,
            batch_rows=batch_rows, batch_indices=batch_indices, pre_update_logits=pre_update_logits,
        )

    def emit_evaluation(self, *, arm, scale_n, train_seed, epoch, dev_loss, dev_best_rate,
                        stage="dev-fast-128"):
        return super().emit_evaluation(
            trial=make_trial_label(arm, scale_n, train_seed), epoch=epoch,
            dev_loss=dev_loss, dev_best_rate=dev_best_rate, stage=stage,
        )
