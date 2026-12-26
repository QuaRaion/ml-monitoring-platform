from monitoring.calibration import logit_figure


def logit_linearity(current, reference, metrics):
    """Предсказанный логит против эмпирического по бакетам скора."""
    return logit_figure(current, reference)
