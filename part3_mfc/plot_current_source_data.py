"""Redraw permitted HUP060 public Source Data only; never execute a model."""
from pathlib import Path
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]

def draw(number,output):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise RuntimeError('Use a new empty output directory; no frozen export overwrite')
    if number==9:
        return subprocess.run([sys.executable,'-B',str(ROOT/'part3_mfc/plot_physicad_controller_baselines.py'),
                               '--outdir',str(output)],check=False).returncode
    if number==7:
        name='plot_ablation_original_style.py'
        source=ROOT/'output/part3/source_data/figure_07'
        flags=['--source-dir',str(source),'--output-dir',str(output)]
        return subprocess.run([sys.executable,'-B',str(ROOT/'part3_mfc'/name),*flags],check=False).returncode
    if number==10:
        raise RuntimeError('Default verifies approved raw/median loss exports; exact eight-panel redraw uses plot_loss_approved.py with separately supplied history, never an implicit data open')
    if number==6:
        if __package__:
            from .figure_06_actor_wgan_control import redraw
        else:
            from figure_06_actor_wgan_control import redraw
        return redraw(output)
    if number!=8:raise ValueError('Unsupported current figure')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd

    source = ROOT / 'output/part3/source_data/figure_08'
    density = pd.read_csv(source / 'source_data_actor_wgan_all36_densities.csv')
    metrics = pd.read_csv(source / 'source_data_all36_metrics.csv').set_index('channel')
    series = ('Observed ictal', 'Free Graph–RC', 'Preictal reference', 'WGAN-GP Full')
    display = (*series[:3], 'Full')
    colors = ('#272727', '#9A9A9A', '#3C8D62', '#2166AC')
    styles = ('-', ':', '-.', '-')
    # These five title colours are a display convention in the submitted plate;
    # the separate dot directly encodes the input mask from the metrics table.
    highlighted = {'RPFa1', 'RPFa2', 'RPFa3', 'RPFb1', 'RPFc1'}
    if (len(metrics) != 36 or not metrics.index.is_unique or set(metrics.index) != set(density.channel)
            or set(density.series) != set(series)
            or not np.isclose(metrics.occupation_w1_wgangp_full_to_reference.mean(), .07884653864148419, rtol=0, atol=1e-12)):
        raise ValueError('Incorrect complete HUP060 Fig. 5 source tables')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,'axes.labelsize':9,
        'xtick.labelsize':9,'ytick.labelsize':9,'axes.titlesize':9,'axes.linewidth':.8,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    fig, axes = plt.subplots(6, 6, figsize=(170/25.4, 180/25.4), sharex=True)
    for c, channel in enumerate(metrics.index):
        ax = axes.flat[c]
        row, col = divmod(c, 6)
        ax.set_position([.030+col*.160, (180-29.7-row*24.66-17.1)/180, .145, 17.1/180])
        maximum = 0
        for label, color, style in zip(series, colors, styles):
            d = density.loc[density.channel.eq(channel) & density.series.eq(label)]
            if d.empty or not d.standardized_amplitude.is_monotonic_increasing:
                raise ValueError(f'Invalid density coordinates: {channel}/{label}')
            width = .95 if label == series[-1] else .90 if label == series[2] else .75
            alpha = .78 if label == series[0] else .82 if label == series[1] else .92 if label == series[2] else 1
            ax.plot(d.standardized_amplitude, d.density, color=color, ls=style, lw=width, alpha=alpha)
            maximum = max(maximum, float(d.density.max()))
        metric = metrics.loc[channel]
        direct = str(metric.direct_actuator).lower() == 'true'
        colour = '#B64342' if channel in highlighted else '#5B7FCA' if direct else '#606060'
        ax.set_title(channel + ('●' if direct else '') +
                     f'\n{metric.occupation_w1_free_to_reference:.3f} → {metric.occupation_w1_wgangp_full_to_reference:.3f}',
                     fontsize=9, fontweight='bold', color=colour, pad=2)
        ax.set_ylim(0, maximum*1.50)
        ax.set_xlim(d.standardized_amplitude.min(), d.standardized_amplitude.max())
        ax.set_yticks([])
        ax.set_xticks([-1, 0, 1])
        ax.tick_params(axis='x', labelbottom=row == 5, labelsize=9, length=2)
    handles = [Line2D([], [], color=c, ls=s, lw=1.2, label=l) for c,s,l in zip(colors,styles,display)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52,.947), ncol=4, fontsize=9,
               columnspacing=.5, handlelength=1.3)
    fig.text(.09,.984,'HUP060: all-contact responses under Full',va='top',fontsize=10,fontweight='bold')
    fig.supxlabel('Standardized amplitude',fontsize=9,y=2.16/180)
    output.mkdir(parents=True, exist_ok=True)
    stem = 'hup060_actor_wgan_all36_distribution_grid'
    for extension in ('pdf','png','svg'):
        kwargs = {'metadata': {'CreationDate': None, 'ModDate': None}} if extension == 'pdf' else {}
        fig.savefig(output/(stem+'.'+extension), dpi=300, facecolor='white', **kwargs)
    plt.close(fig)
    print(json.dumps(dict(status='public_SourceData_redrawn',figure=5,channels=36,density_curves=144,
                          model_evaluated=False,training_started=False),indent=2))
    return 0
