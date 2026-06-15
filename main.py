"""
Четыре целевых эксперимента по замечаниям научного руководителя
================================================================
1. Анализ метрик: confusion matrix, распределение предсказаний
2. Проверка гипотезы bias-variance (многократные запуски)
3. Чувствительность Bagging к числу классификаторов N
4. Линейно разделимые vs неразделимые классы

Датасеты: Iris, Wine (без Breast Cancer — долго считается)
Классификаторы: локальные SVC и QSVC (симуляция через Qiskit Aer)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier

# ── Qiskit (локальная симуляция) ──────────────────────────────────────────────
try:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.primitives import StatevectorSampler as Sampler
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    QISKIT_OK = True
    print("✅ Qiskit доступен — используется локальная симуляция")
except Exception as e:
    QISKIT_OK = False
    print(f"⚠️  Qiskit недоступен: {e}\n   Квантовые методы будут пропущены")


# ══════════════════════════════════════════════════════════════════════════════
# Вспомогательные функции
# ══════════════════════════════════════════════════════════════════════════════

def make_qsvc(n_features: int):
    if not QISKIT_OK:
        return None
    from qiskit.primitives import Sampler as LegacySampler
    from qiskit_algorithms.state_fidelities import ComputeUncompute

    feature_map = ZZFeatureMap(feature_dimension=n_features, reps=2)
    sampler = LegacySampler()  # используем LegacySampler вместо StatevectorSampler
    fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)
    return QSVC(quantum_kernel=kernel)


def make_svc(rs=42):
    return SVC(kernel='rbf', random_state=rs)


def metrics_dict(y_true, y_pred):
    return {
        'Accuracy' : accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='binary',
                                     pos_label=1, zero_division=0),
        'Recall'   : recall_score(y_true, y_pred, average='binary',
                                  pos_label=1, zero_division=0),
        'F1'       : f1_score(y_true, y_pred, average='binary',
                              pos_label=1, zero_division=0),
    }


def print_header(title: str):
    print(f"\n{'═'*72}")
    print(f"  {title}")
    print(f"{'═'*72}")


# ══════════════════════════════════════════════════════════════════════════════
# Подготовка датасетов
# ══════════════════════════════════════════════════════════════════════════════

def get_iris_separable():
    """Iris классы 0 vs 1 — почти линейно разделимы."""
    iris = load_iris()
    mask = iris.target < 2
    X, y = iris.data[mask], iris.target[mask]
    y = np.where(y == 0, -1, 1)
    return MinMaxScaler().fit_transform(X), y, 'Iris (0 vs 1, разделимые)'


def get_iris_nonseparable():
    """Iris классы 1 vs 2 — НЕ линейно разделимы."""
    iris = load_iris()
    mask = iris.target > 0
    X, y = iris.data[mask], iris.target[mask]
    y = np.where(y == 1, -1, 1)
    return MinMaxScaler().fit_transform(X), y, 'Iris (1 vs 2, неразделимые)'


def get_wine():
    """Wine классы 0 vs 1, PCA → 4 признака."""
    from sklearn.decomposition import PCA
    wine = load_wine()
    mask = wine.target < 2
    X, y = wine.data[mask], wine.target[mask]
    y = np.where(y == 0, -1, 1)
    X = PCA(n_components=4).fit_transform(MinMaxScaler().fit_transform(X))
    return MinMaxScaler().fit_transform(X), y, 'Wine (0 vs 1)'


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 1 — Анализ метрик и confusion matrix
# ══════════════════════════════════════════════════════════════════════════════

def experiment_1_metrics_analysis():
    print_header("ЭКСПЕРИМЕНТ 1: Почему расходятся метрики у ансамблей")

    datasets = [get_iris_separable(), get_iris_nonseparable(), get_wine()]
    methods  = ['SVC', 'Bagging(SVC)', 'QSVC']
    rs = 42

    # Сетка: строки = датасеты, столбцы = методы (confusion matrix)
    fig, axes = plt.subplots(len(datasets), len(methods),
                             figsize=(14, 4 * len(datasets)),
                             facecolor='#0f0f1a')
    fig.suptitle(' Confusion matrix и метрики по методам',
                 color='white', fontsize=14, fontweight='bold', y=1.01)

    for di, (X, y, ds_name) in enumerate(datasets):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, train_size=0.3, random_state=rs, stratify=y)
        n_feat = X.shape[1]

        # Считаем предсказания
        preds = {}

        svc = make_svc(rs)
        svc.fit(X_tr, y_tr)
        preds['SVC'] = svc.predict(X_te)

        bag = BaggingClassifier(estimator=make_svc(rs), n_estimators=5,
                                max_samples=0.8, random_state=rs)
        bag.fit(X_tr, y_tr)
        preds['Bagging(SVC)'] = bag.predict(X_te)

        if QISKIT_OK:
            qsvc = make_qsvc(n_feat)
            qsvc.fit(X_tr, y_tr)
            preds['QSVC'] = qsvc.predict(X_te)
        else:
            preds['QSVC'] = np.zeros_like(y_te)

        # Печатаем метрики в консоль
        print(f"\n  Датасет: {ds_name}")
        print(f"  Распределение классов в тесте: "
              f"-1: {(y_te==-1).sum()}, +1: {(y_te==1).sum()}")
        print(f"  {'Метод':<16} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
        print(f"  {'─'*44}")
        for m_name, y_pred in preds.items():
            met = metrics_dict(y_te, y_pred)
            print(f"  {m_name:<16} "
                  f"{met['Accuracy']:>6.3f} {met['Precision']:>6.3f} "
                  f"{met['Recall']:>6.3f} {met['F1']:>6.3f}")

        # Confusion matrix на графике
        for mi, m_name in enumerate(methods):
            ax = axes[di, mi]
            ax.set_facecolor('#161625')
            cm = confusion_matrix(y_te, preds[m_name], labels=[-1, 1])
            im = ax.imshow(cm, cmap='Blues', vmin=0)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, str(cm[r, c]),
                            ha='center', va='center',
                            color='white', fontsize=14, fontweight='bold')
            ax.set_xticks([0, 1]); ax.set_xticklabels(['-1', '+1'], color='#ccccdd')
            ax.set_yticks([0, 1]); ax.set_yticklabels(['-1', '+1'], color='#ccccdd')
            if di == 0:
                ax.set_title(m_name, color='white', fontsize=11, fontweight='bold')
            if mi == 0:
                ax.set_ylabel(ds_name, color='#aaccff', fontsize=9)
            ax.set_xlabel('Предсказано', color='#888899', fontsize=8)

    plt.tight_layout()
    plt.savefig('exp1_confusion_matrix.png', dpi=130, bbox_inches='tight',
                facecolor='#0f0f1a')
    print("\n  ✅ График: exp1_confusion_matrix.png")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 2 — Проверка гипотезы bias-variance
# ══════════════════════════════════════════════════════════════════════════════

def experiment_2_bias_variance():
    print_header("ЭКСПЕРИМЕНТ 2: Проверка гипотезы bias-variance")
    print("  Bagging снижает дисперсию, Boosting снижает смещение.")
    print("  Запускаем каждый метод 10 раз с разными random_state.\n")

    X, y, ds_name = get_iris_nonseparable()   # неразделимые — интереснее
    N_RUNS = 10
    N_EST  = 5

    methods = {
        'SVC (одиночный)': [],
        'Bagging SVC'    : [],
        'QSVC (одиночный)': [],
    }

    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.calibration import CalibratedClassifierCV

    for run in range(N_RUNS):
        rs = run * 7 + 42
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, train_size=0.3, random_state=rs, stratify=y)
        n_feat = X.shape[1]

        # SVC одиночный
        svc = make_svc(rs); svc.fit(X_tr, y_tr)
        methods['SVC (одиночный)'].append(
            metrics_dict(y_te, svc.predict(X_te))
        )

        # Bagging
        bag = BaggingClassifier(estimator=make_svc(rs), n_estimators=N_EST,
                                max_samples=0.8, random_state=rs)
        bag.fit(X_tr, y_tr)
        methods['Bagging SVC'].append(
            metrics_dict(y_te, bag.predict(X_te))
        )

        # QSVC
        if QISKIT_OK:
            qsvc = make_qsvc(n_feat); qsvc.fit(X_tr, y_tr)
            methods['QSVC (одиночный)'].append(
                metrics_dict(y_te, qsvc.predict(X_te))
            )
        else:
            methods['QSVC (одиночный)'].append(
                {'Accuracy': 0, 'Precision': 0, 'Recall': 0, 'F1': 0}
            )

        print(f"  Запуск {run+1:02d}/{N_RUNS} завершён (rs={rs})", flush=True)

    # Считаем среднее и стандартное отклонение
    print(f"\n  Датасет: {ds_name} | Запусков: {N_RUNS}")
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1']
    print(f"\n  {'Метод':<22} {'Метрика':<12} {'Среднее':>8} {'Std':>8} "
          f"{'Интерпретация'}")
    print(f"  {'─'*72}")

    fig, axes = plt.subplots(1, len(metric_names),
                             figsize=(18, 5), facecolor='#0f0f1a')
    fig.suptitle(
        f' Bias-Variance ({ds_name}, {N_RUNS} запусков)\n'
        'Высокий Std = высокая дисперсия',
        color='white', fontsize=13, fontweight='bold'
    )

    colors = {'SVC (одиночный)': '#2e6da4',
              'Bagging SVC'    : '#4a9fd4',
              'QSVC (одиночный)': '#b03030'}

    for mi, metric in enumerate(metric_names):
        ax = axes[mi]
        ax.set_facecolor('#161625')

        for m_name, runs in methods.items():
            vals = [r[metric] for r in runs]
            mean = np.mean(vals)
            std  = np.std(vals)

            # Вывод в консоль
            interp = ('↓ низкая дисперсия' if std < 0.03
                      else '↑ высокая дисперсия')
            print(f"  {m_name:<22} {metric:<12} {mean:>8.4f} {std:>8.4f}  {interp}")

            # Boxplot
            bp = ax.boxplot(vals, positions=[list(methods.keys()).index(m_name)],
                            widths=0.5, patch_artist=True,
                            medianprops=dict(color='white', linewidth=2),
                            boxprops=dict(facecolor=colors[m_name], alpha=0.7),
                            whiskerprops=dict(color='#aaaacc'),
                            capprops=dict(color='#aaaacc'),
                            flierprops=dict(markerfacecolor='white',
                                           marker='o', markersize=4))

        ax.set_title(metric, color='white', fontsize=11)
        ax.set_facecolor('#161625')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(list(methods.keys()), color='#ccccdd',
                           fontsize=7.5, rotation=15)
        ax.set_ylim(0, 1.1)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25, color='white')
        ax.tick_params(axis='y', colors='#aaaacc')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')

    plt.tight_layout()
    plt.savefig('exp2_bias_variance.png', dpi=130, bbox_inches='tight',
                facecolor='#0f0f1a')
    print("\n  ✅ График: exp2_bias_variance.png")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 3 — Чувствительность Bagging к N
# ══════════════════════════════════════════════════════════════════════════════

def experiment_3_bagging_n_sensitivity():
    print_header("Чувствительность Bagging к числу классификаторов N")

    datasets = [
        get_iris_separable(),
        get_iris_nonseparable(),
        get_wine(),
    ]
    N_VALUES = [1, 2, 3, 5, 7, 10, 15]
    N_RUNS   = 5   # усредняем по нескольким запускам
    metric   = 'F1'

    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(18, 5), facecolor='#0f0f1a')
    fig.suptitle(
        'Качество Bagging(SVC) vs число классификаторов N\n'
        f'Метрика: {metric}, усреднено по {N_RUNS} запускам',
        color='white', fontsize=13, fontweight='bold'
    )

    for di, (X, y, ds_name) in enumerate(datasets):
        ax = axes[di]
        ax.set_facecolor('#161625')

        means, stds = [], []
        print(f"\n  Датасет: {ds_name}")
        print(f"  {'N':>4}  {'Mean F1':>8}  {'Std':>8}")
        print(f"  {'─'*24}")

        for N in N_VALUES:
            run_scores = []
            for run in range(N_RUNS):
                rs = run * 13 + 7
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, train_size=0.3, random_state=rs, stratify=y)
                bag = BaggingClassifier(
                    estimator=make_svc(rs),
                    n_estimators=N,
                    max_samples=0.8,
                    random_state=rs
                )
                bag.fit(X_tr, y_tr)
                run_scores.append(
                    metrics_dict(y_te, bag.predict(X_te))[metric]
                )
            m, s = np.mean(run_scores), np.std(run_scores)
            means.append(m); stds.append(s)
            print(f"  {N:>4}  {m:>8.4f}  {s:>8.4f}")

        means = np.array(means); stds = np.array(stds)

        ax.plot(N_VALUES, means, color='#4a9fd4', linewidth=2,
                marker='o', markersize=7, markerfacecolor='white',
                markeredgecolor='#4a9fd4', zorder=3)
        ax.fill_between(N_VALUES, means - stds, means + stds,
                        color='#4a9fd4', alpha=0.18)

        # Отмечаем точку насыщения (где прирост < 0.005)
        for i in range(1, len(means)):
            if abs(means[i] - means[i-1]) < 0.005:
                ax.axvline(x=N_VALUES[i], color='#e0c040', linewidth=1,
                           linestyle='--', alpha=0.6)
                ax.text(N_VALUES[i] + 0.2, means[i] + 0.01,
                        f'plateau\nN={N_VALUES[i]}',
                        color='#e0c040', fontsize=8)
                break

        ax.set_title(ds_name, color='white', fontsize=10)
        ax.set_xlabel('N (число классификаторов)', color='#888899')
        ax.set_ylabel(metric, color='#888899')
        ax.set_ylim(0, 1.1)
        ax.set_xticks(N_VALUES)
        ax.tick_params(colors='#aaaacc')
        ax.yaxis.grid(True, linestyle='--', alpha=0.25, color='white')
        ax.xaxis.grid(True, linestyle='--', alpha=0.15, color='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')

    plt.tight_layout()
    plt.savefig('exp3_bagging_n_sensitivity.png', dpi=130,
                bbox_inches='tight', facecolor='#0f0f1a')
    print("\n  ✅ График: exp3_bagging_n_sensitivity.png")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 4 — Линейно разделимые vs неразделимые классы
# ══════════════════════════════════════════════════════════════════════════════

def experiment_4_separability():
    print_header("Линейно разделимые vs неразделимые классы")
    print("  Iris 0 vs 1 — почти линейно разделимы")
    print("  Iris 1 vs 2 — НЕ линейно разделимы\n")

    sep_data  = get_iris_separable()
    nsep_data = get_iris_nonseparable()

    rs      = 42
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']

    all_results = {}

    for X, y, ds_name in [sep_data, nsep_data]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, train_size=0.3, random_state=rs, stratify=y)
        n_feat = X.shape[1]
        res = {}

        # SVC
        svc = make_svc(rs); svc.fit(X_tr, y_tr)
        res['SVC'] = metrics_dict(y_te, svc.predict(X_te))

        # Bagging SVC
        bag = BaggingClassifier(estimator=make_svc(rs), n_estimators=5,
                                max_samples=0.8, random_state=rs)
        bag.fit(X_tr, y_tr); res['Bagging'] = metrics_dict(y_te, bag.predict(X_te))

        # QSVC
        if QISKIT_OK:
            qsvc = make_qsvc(n_feat); qsvc.fit(X_tr, y_tr)
            res['QSVC'] = metrics_dict(y_te, qsvc.predict(X_te))
        else:
            res['QSVC'] = {m: 0.0 for m in metrics}

        # Bagging QSVC
        if QISKIT_OK:
            from collections import Counter
            class SimpleQBagging:
                def __init__(self, X, y, N=5, rs=42):
                    self.clfs = []
                    np.random.seed(rs)
                    for i in range(N):
                        idx = np.random.choice(len(X),
                                               int(len(X)*0.8), replace=True)
                        c = make_qsvc(X.shape[1])
                        c.fit(X[idx], y[idx])
                        self.clfs.append(c)
                def predict(self, X):
                    all_p = np.array([c.predict(X) for c in self.clfs])
                    return np.array([
                        Counter(col).most_common(1)[0][0]
                        for col in all_p.T
                    ])
            qbag = SimpleQBagging(X_tr, y_tr, N=5, rs=rs)
            res['Bagging QSVC'] = metrics_dict(y_te, qbag.predict(X_te))
        else:
            res['Bagging QSVC'] = {m: 0.0 for m in metrics}

        all_results[ds_name] = res

        # Вывод в консоль
        print(f"  {ds_name}")
        print(f"  {'Метод':<16} " + " ".join(f"{m:>10}" for m in metrics))
        print(f"  {'─'*60}")
        for m_name, met in res.items():
            row = " ".join(f"{met[m]:>10.4f}" for m in metrics)
            print(f"  {m_name:<16} {row}")
        print()

    # График: две группы столбцов — разделимые vs неразделимые
    method_names = list(next(iter(all_results.values())).keys())
    ds_names     = list(all_results.keys())
    x            = np.arange(len(method_names))
    width        = 0.35

    colors_ds = ['#2e6da4', '#b03030']

    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 5),
                             facecolor='#0f0f1a')
    fig.suptitle(
        'Линейно разделимые vs неразделимые классы\n'
        'Синий = разделимые (Iris 0v1), Красный = неразделимые (Iris 1v2)',
        color='white', fontsize=13, fontweight='bold'
    )

    for mi, metric in enumerate(metrics):
        ax = axes[mi]
        ax.set_facecolor('#161625')

        for di, ds_name in enumerate(ds_names):
            vals = [all_results[ds_name][m][metric] for m in method_names]
            offset = (di - 0.5) * width
            bars = ax.bar(x + offset, vals, width=width,
                          color=colors_ds[di], alpha=0.85,
                          edgecolor='#ffffff22', linewidth=0.5,
                          label=ds_name)
            for bar, val in zip(bars, vals):
                if val > 0.01:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.015,
                            f'{val:.2f}', ha='center', va='bottom',
                            fontsize=7, color='white')

        ax.set_title(metric, color='white', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, color='#ccccdd', fontsize=8.5)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['.0', '.25', '.50', '.75', '1.0'],
                           color='#aaaacc', fontsize=8)
        ax.yaxis.grid(True, linestyle='--', alpha=0.25, color='white')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333355')
        if mi == 0:
            ax.legend(fontsize=8, facecolor='#1e1e33',
                      edgecolor='#444466', labelcolor='white')

    plt.tight_layout()
    plt.savefig('exp4_separability.png', dpi=130, bbox_inches='tight',
                facecolor='#0f0f1a')
    print("  ✅ График: exp4_separability.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 72)
    print("  ЧЕТЫРЕ ЦЕЛЕВЫХ ЭКСПЕРИМЕНТА")
    print("  по замечаниям научного руководителя")
    print("=" * 72)

    experiment_1_metrics_analysis()
    experiment_2_bias_variance()
    experiment_3_bagging_n_sensitivity()
    experiment_4_separability()

    print(f"\n{'═'*72}")
    print("  ВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("  Графики сохранены:")
    print("    exp1_confusion_matrix.png")
    print("    exp2_bias_variance.png")
    print("    exp3_bagging_n_sensitivity.png")
    print("    exp4_separability.png")
    print(f"{'═'*72}")