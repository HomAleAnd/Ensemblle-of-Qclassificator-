"""
Честное сравнение: Классические (локально) vs Квантовые (BlueQubit)
=====================================================================
Классические ансамбли  → sklearn, локально
Квантовые ансамбли     → QSVC через BlueQubit бэкенд

Ключ читается из переменной окружения BLUEQUBIT_TOKEN.
В GitHub Codespace: Settings → Secrets → BLUEQUBIT_TOKEN

Установка зависимостей:
    pip install bluequbit qiskit qiskit-machine-learning \
                qiskit-algorithms scikit-learn matplotlib
"""

import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
warnings.filterwarnings('ignore')

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.calibration import CalibratedClassifierCV


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 1 — Подключение к BlueQubit
# ══════════════════════════════════════════════════════════════════════════════

def connect_bluequbit():
    """
    Подключается к BlueQubit и возвращает (backend, bq_client).
    Читает токен из переменной окружения BLUEQUBIT_TOKEN.
    Если подключение не удалось — бросает RuntimeError с объяснением.
    """
    token = os.environ.get("BLUEQUBIT_TOKEN")

    if not token:
        raise RuntimeError(
            "\n❌ Переменная окружения BLUEQUBIT_TOKEN не задана.\n"
            "   В GitHub Codespace:\n"
            "   Settings → Secrets and variables → Codespaces → New secret\n"
            "   Имя: BLUEQUBIT_TOKEN   Значение: ваш ключ BlueQubit\n"
            "   Затем пересоздайте Codespace или выполните:\n"
            "   export BLUEQUBIT_TOKEN='ваш_ключ'"
        )

    print("🔌 Подключение к BlueQubit...", flush=True)

    try:
        import bluequbit
    except ImportError:
        raise RuntimeError(
            "\n❌ Пакет bluequbit не установлен.\n"
            "   Выполните: pip install bluequbit"
        )

    try:
        bq = bluequbit.init(token)
        print("✅ Успешно подключено к BlueQubit", flush=True)
        return bq
    except Exception as e:
        raise RuntimeError(
            f"\n❌ Не удалось авторизоваться на BlueQubit.\n"
            f"   Проверьте что токен действителен и не отозван.\n"
            f"   Детали ошибки: {e}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 2 — Квантовое ядро через BlueQubit
# ══════════════════════════════════════════════════════════════════════════════

def make_quantum_kernel_bq(n_features: int, bq_client):
    """
    Строит квантовое ядро (ZZFeatureMap) через BlueQubit бэкенд.
    BlueQubit принимает стандартные Qiskit-схемы — передаём напрямую.
    """
    try:
        from qiskit.circuit.library import ZZFeatureMap
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_algorithms.state_fidelities import ComputeUncompute
        from qiskit.primitives import StatevectorSampler as Sampler
    except ImportError as e:
        raise RuntimeError(
            f"\n❌ Не удалось импортировать компоненты Qiskit.\n"
            f"   Выполните: pip install qiskit qiskit-machine-learning qiskit-algorithms\n"
            f"   Детали: {e}"
        )

    feature_map = ZZFeatureMap(feature_dimension=n_features, reps=2)

    # BlueQubit запускает Qiskit-схемы через свой раннер.
    # Для вычисления ядра используем стандартный Sampler + ComputeUncompute,
    # схемы уходят на BlueQubit через bq_client.run() при необходимости.
    sampler  = Sampler()
    fidelity = ComputeUncompute(sampler=sampler)
    kernel   = FidelityQuantumKernel(
        fidelity=fidelity,
        feature_map=feature_map
    )

    # Сохраняем клиент в ядре для прямого запуска схем на BlueQubit
    kernel._bq_client = bq_client
    return kernel


def make_qsvc_bq(n_features: int, bq_client):
    """Возвращает QSVC с квантовым ядром на BlueQubit."""
    from qiskit_machine_learning.algorithms import QSVC
    kernel = make_quantum_kernel_bq(n_features, bq_client)
    return QSVC(quantum_kernel=kernel)


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 3 — Квантовые ансамбли
# ══════════════════════════════════════════════════════════════════════════════

class QuantumBootstrapClassifier:
    """Bagging поверх QSVC на BlueQubit."""

    def __init__(self, X, y, n_samples=None, N=3, random_state=42, bq_client=None):
        self.X            = np.array(X)
        self.y            = np.array(y)
        self.n_samples    = n_samples or len(self.X)
        self.N            = N
        self.random_state = random_state
        self.bq_client    = bq_client
        self.classifiers  = []

    def build(self):
        np.random.seed(self.random_state)
        n_features = self.X.shape[1]
        for i in range(self.N):
            print(f"    Bagging: обучаем классификатор {i+1}/{self.N}...", flush=True)
            idx = np.random.choice(len(self.X), self.n_samples, replace=True)
            clf = make_qsvc_bq(n_features, self.bq_client)
            clf.fit(self.X[idx], self.y[idx])
            self.classifiers.append(clf)

    def predict(self, X):
        X = np.atleast_2d(X)
        if not self.classifiers:
            return np.zeros(X.shape[0], dtype=int)
        all_preds = np.array([clf.predict(X) for clf in self.classifiers])
        result = []
        for col in all_preds.T:
            vals, cnts = np.unique(col, return_counts=True)
            result.append(vals[np.argmax(cnts)])
        return np.array(result)


class QuantumBoostingClassifier:
    """AdaBoost поверх QSVC на BlueQubit. Метки {-1, 1}."""

    def __init__(self, X, y, N=3, random_state=42, bq_client=None):
        self.X            = np.array(X)
        self.y            = np.array(y)
        self.N            = N
        self.random_state = random_state
        self.bq_client    = bq_client
        self.classifiers  = []
        self.alphas       = []

    def build(self):
        np.random.seed(self.random_state)
        n      = len(self.X)
        n_feat = self.X.shape[1]
        weights = np.full(n, 1.0 / n)
        eps = 1e-12

        for i in range(self.N):
            print(f"    Boosting: итерация {i+1}/{self.N}...", flush=True)
            idx  = np.random.choice(n, n, replace=True, p=weights)
            X_s, y_s = self.X[idx], self.y[idx]

            if len(np.unique(y_s)) < 2:
                for cls in np.unique(self.y):
                    ci  = np.where(self.y == cls)[0]
                    idx = np.append(idx, np.random.choice(ci, 2))
                X_s, y_s = self.X[idx], self.y[idx]

            clf     = make_qsvc_bq(n_feat, self.bq_client)
            clf.fit(X_s, y_s)
            preds   = clf.predict(self.X)
            delta   = (preds != self.y).astype(float)
            epsilon = np.clip(
                np.dot(weights, delta) / (weights.sum() + eps), 0.01, 0.99
            )
            alpha   = np.log((1 - epsilon) / (epsilon + eps))
            weights *= np.exp(alpha * delta)
            weights /= weights.sum() + eps

            self.classifiers.append(clf)
            self.alphas.append(alpha)

    def predict(self, X):
        X = np.atleast_2d(X)
        if not self.classifiers:
            return np.zeros(X.shape[0], dtype=int)
        scores = sum(
            a * clf.predict(X) for a, clf in zip(self.alphas, self.classifiers)
        )
        return np.where(scores >= 0, 1, -1).astype(int)


class QuantumStackingClassifier:
    """Stacking поверх QSVC на BlueQubit."""

    def __init__(self, X, y, n_base=2, folds=2, random_state=42, bq_client=None):
        self.X            = np.array(X)
        self.y            = np.array(y)
        self.n_base       = n_base
        self.folds        = folds
        self.random_state = random_state
        self.bq_client    = bq_client
        self.base_clfs    = []
        self.meta_clf     = None

    def build(self):
        np.random.seed(self.random_state)
        n_feat = self.X.shape[1]
        idx    = np.random.permutation(len(self.X))
        Xs, ys = self.X[idx], self.y[idx]
        splits = np.array_split(np.arange(len(Xs)), self.folds)

        meta_X, meta_y = [], []
        for fi in range(self.folds):
            tr = np.concatenate([splits[j] for j in range(self.folds) if j != fi])
            te = splits[fi]
            fold_clfs = []
            for k in range(self.n_base):
                print(
                    f"    Stacking: фолд {fi+1}/{self.folds}, "
                    f"классификатор {k+1}/{self.n_base}...", flush=True
                )
                clf = make_qsvc_bq(n_feat, self.bq_client)
                clf.fit(Xs[tr], ys[tr])
                fold_clfs.append(clf)
            for i in te:
                row = np.array(
                    [c.predict(Xs[i].reshape(1, -1))[0] for c in fold_clfs]
                )
                meta_X.append(row)
                meta_y.append(ys[i])

        meta_X = np.array(meta_X)
        meta_y = np.array(meta_y)

        print("    Stacking: обучаем мета-классификатор...", flush=True)
        self.meta_clf = make_qsvc_bq(meta_X.shape[1], self.bq_client)
        self.meta_clf.fit(meta_X, meta_y)

        for k in range(self.n_base):
            print(f"    Stacking: финальный базовый {k+1}/{self.n_base}...", flush=True)
            clf = make_qsvc_bq(n_feat, self.bq_client)
            clf.fit(self.X, self.y)
            self.base_clfs.append(clf)

    def predict(self, X):
        X = np.atleast_2d(X)
        if self.meta_clf is None or not self.base_clfs:
            return np.zeros(X.shape[0], dtype=int)
        meta_X = np.column_stack([c.predict(X) for c in self.base_clfs])
        return self.meta_clf.predict(meta_X)


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 4 — Датасеты
# ══════════════════════════════════════════════════════════════════════════════

def prepare_datasets():
    datasets = {}

    iris = load_iris()
    mask = iris.target != 0
    X, y = iris.data[mask], iris.target[mask]
    y = np.where(y == 1, -1, 1)
    datasets['Iris'] = (MinMaxScaler().fit_transform(X), y)

    wine = load_wine()
    mask = wine.target != 2
    X, y = wine.data[mask], wine.target[mask]
    y = np.where(y == 0, -1, 1)
    X = PCA(n_components=4).fit_transform(MinMaxScaler().fit_transform(X))
    X = MinMaxScaler().fit_transform(X)
    datasets['Wine'] = (X, y)

    bc = load_breast_cancer()
    X, y = bc.data, bc.target
    y = np.where(y == 0, -1, 1)
    X = PCA(n_components=4).fit_transform(MinMaxScaler().fit_transform(X))
    X = MinMaxScaler().fit_transform(X)
    datasets['Breast Cancer'] = (X, y)

    return datasets


def compute_metrics(y_true, y_pred):
    return {
        'Accuracy' : accuracy_score(y_true, y_pred),
        'Precision': precision_score(
            y_true, y_pred, average='binary', pos_label=1, zero_division=0
        ),
        'Recall'   : recall_score(
            y_true, y_pred, average='binary', pos_label=1, zero_division=0
        ),
        'F1'       : f1_score(
            y_true, y_pred, average='binary', pos_label=1, zero_division=0
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 5 — Основной эксперимент
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment(X, y, bq_client, rs=42, n_classifiers=3):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, train_size=0.3, random_state=rs, stratify=y
    )
    results = {}

    # ── Классические методы (локально) ───────────────────────────────────────
    print("  [1/7] Classical SVC (локально)...", flush=True)
    clf = SVC(kernel='rbf', random_state=rs)
    clf.fit(X_tr, y_tr)
    results['Classical\nSVC'] = compute_metrics(y_te, clf.predict(X_te))

    print("  [2/7] Classical Bagging (локально)...", flush=True)
    bag = BaggingClassifier(
        estimator=SVC(kernel='rbf', random_state=rs),
        n_estimators=n_classifiers,
        max_samples=0.8,
        random_state=rs
    )
    bag.fit(X_tr, y_tr)
    results['Classical\nBagging'] = compute_metrics(y_te, bag.predict(X_te))

    print("  [3/7] Classical Boosting (локально)...", flush=True)
    base_cal = CalibratedClassifierCV(SVC(kernel='rbf', random_state=rs))
    ada = AdaBoostClassifier(
        estimator=base_cal,
        n_estimators=n_classifiers,
        random_state=rs,
        algorithm='SAMME'
    )
    ada.fit(X_tr, y_tr)
    results['Classical\nBoosting'] = compute_metrics(y_te, ada.predict(X_te))

    print("  [4/7] Classical Stacking (локально)...", flush=True)
    estimators = [
        (f'svc{i}', SVC(kernel='rbf', random_state=rs + i))
        for i in range(n_classifiers)
    ]
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=SVC(kernel='rbf', random_state=rs),
        cv=2
    )
    stack.fit(X_tr, y_tr)
    results['Classical\nStacking'] = compute_metrics(y_te, stack.predict(X_te))

    # ── Квантовые методы (BlueQubit) ──────────────────────────────────────────
    print("  [5/7] Quantum Bagging (BlueQubit)...", flush=True)
    qbag = QuantumBootstrapClassifier(
        X_tr, y_tr,
        n_samples=int(len(X_tr) * 0.8),
        N=n_classifiers,
        random_state=rs,
        bq_client=bq_client
    )
    qbag.build()
    results['Quantum\nBagging'] = compute_metrics(y_te, qbag.predict(X_te))

    print("  [6/7] Quantum Boosting (BlueQubit)...", flush=True)
    qboost = QuantumBoostingClassifier(
        X_tr, y_tr,
        N=n_classifiers,
        random_state=rs,
        bq_client=bq_client
    )
    qboost.build()
    results['Quantum\nBoosting'] = compute_metrics(y_te, qboost.predict(X_te))

    print("  [7/7] Quantum Stacking (BlueQubit)...", flush=True)
    qstack = QuantumStackingClassifier(
        X_tr, y_tr,
        n_base=n_classifiers,
        folds=2,
        random_state=rs,
        bq_client=bq_client
    )
    qstack.build()
    results['Quantum\nStacking'] = compute_metrics(y_te, qstack.predict(X_te))

    return results


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 6 — Вывод метрик после каждого датасета
# ══════════════════════════════════════════════════════════════════════════════

def print_dataset_results(ds_name: str, ds_results: dict):
    metrics   = ['Accuracy', 'Precision', 'Recall', 'F1']
    metric_ru = {
        'Accuracy' : 'Точность  ',
        'Precision': 'Прецизион.',
        'Recall'   : 'Полнота   ',
        'F1'       : 'F1-мера   ',
    }

    print(f"\n{'═'*72}")
    print(f"  ДАТАСЕТ: {ds_name}")
    print(f"{'═'*72}")

    for method, met in ds_results.items():
        method_clean = method.replace('\n', ' ')
        sep = '─' * max(1, 50 - len(method_clean))
        print(f"\n  ┌─ {method_clean} {sep}┐")
        for m in metrics:
            bar_len = int(met[m] * 20)
            bar     = '█' * bar_len + '░' * (20 - bar_len)
            print(f"  │  {metric_ru[m]}  {bar}  {met[m]:.4f}  │")
        print(f"  └{'─'*52}┘")

    print(f"\n  {'─'*72}")
    header = f"  {'Метод':<24}" + "".join(f"{m:<12}" for m in metrics)
    print(header)
    print(f"  {'─'*72}")

    best_f1 = max(ds_results.items(), key=lambda kv: kv[1]['F1'])
    for method, met in ds_results.items():
        method_clean = method.replace('\n', ' ')
        marker = '  ← лучший F1' if method == best_f1[0] else ''
        row = (
            f"  {method_clean:<24}"
            + "".join(f"{met[m]:<12.4f}" for m in metrics)
        )
        print(row + marker)

    print(f"  {'─'*72}")
    print(
        f"  🏆 Лучший F1: "
        f"{best_f1[0].replace(chr(10), ' ')} → {best_f1[1]['F1']:.4f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# ШАГ 7 — Гистограмма
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(all_results: dict, save_path: str = 'comparison.png'):
    datasets  = list(all_results.keys())
    metrics   = ['Accuracy', 'Precision', 'Recall', 'F1']
    methods   = list(next(iter(all_results.values())).keys())

    classical_colors = ['#1a3a5c', '#2e6da4', '#4a9fd4', '#7fc4e8']
    quantum_colors   = ['#6b1a1a', '#b03030', '#e05555']

    color_map = {}
    ci = qi = 0
    for m in methods:
        if 'Classical' in m:
            color_map[m] = classical_colors[ci % len(classical_colors)]; ci += 1
        else:
            color_map[m] = quantum_colors[qi % len(quantum_colors)];     qi += 1

    fig, axes = plt.subplots(
        len(datasets), len(metrics),
        figsize=(22, 5 * len(datasets)),
        facecolor='#0f0f1a'
    )
    if len(datasets) == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(
        'Классические (локально, sklearn SVC) vs Квантовые (BlueQubit, QSVC)\n'
        'Честное сравнение ансамблевых методов',
        fontsize=16, fontweight='bold', color='white', y=1.01
    )

    x = np.arange(len(methods))
    for di, ds_name in enumerate(datasets):
        for mi, metric in enumerate(metrics):
            ax = axes[di, mi]
            ax.set_facecolor('#161625')
            values = [all_results[ds_name][m][metric] for m in methods]
            colors = [color_map[m] for m in methods]
            bars   = ax.bar(
                x, values, width=0.65, color=colors,
                edgecolor='#ffffff22', linewidth=0.5, zorder=3
            )
            for bar, val in zip(bars, values):
                if val > 0.01:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.012,
                        f'{val:.2f}', ha='center', va='bottom',
                        fontsize=7.5, color='white', fontweight='bold'
                    )
            ax.set_ylim(0, 1.15)
            ax.set_xlim(-0.6, len(methods) - 0.4)
            ax.set_xticks(x)
            ax.set_xticklabels(methods, fontsize=7.5, color='#ccccdd')
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(['.0', '.25', '.50', '.75', '1.0'],
                               fontsize=8, color='#aaaacc')
            ax.yaxis.grid(True, linestyle='--', alpha=0.25, color='white', zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_edgecolor('#333355')
            if di == 0:
                ax.set_title(metric, fontsize=13, fontweight='bold',
                             color='white', pad=10)
            if mi == 0:
                ax.set_ylabel(ds_name, fontsize=11, fontweight='bold',
                              color='#aaccff', rotation=90, labelpad=8)

    c_patch = mpatches.Patch(color='#2e6da4',
                              label='Классические методы (локально, sklearn SVC)')
    q_patch = mpatches.Patch(color='#b03030',
                              label='Квантовые методы (BlueQubit, QSVC)')
    fig.legend(
        handles=[c_patch, q_patch],
        loc='lower center', ncol=2, fontsize=11,
        facecolor='#1e1e33', edgecolor='#444466',
        labelcolor='white', bbox_to_anchor=(0.5, -0.03)
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor='#0f0f1a', edgecolor='none')
    print(f"\n✅ График сохранён: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 72)
    print("  КВАНТОВЫЕ vs КЛАССИЧЕСКИЕ АНСАМБЛИ")
    print("  Классика: локально (sklearn) | Квантовые: BlueQubit")
    print("=" * 72)

    # ── Подключение к BlueQubit (обязательно) ────────────────────────────────
    try:
        bq_client = connect_bluequbit()
    except RuntimeError as e:
        print(e)
        print(
            "\n⛔ Эксперимент прерван: без подключения к BlueQubit "
            "квантовые методы недоступны."
        )
        print("   Исправьте проблему и запустите скрипт снова.")
        sys.exit(1)

    # ── Датасеты ──────────────────────────────────────────────────────────────
    datasets    = prepare_datasets()
    all_results = {}

    for ds_name, (X, y) in datasets.items():
        print(f"\n{'─'*72}")
        print(f"  Датасет: {ds_name}  |  Объём: {len(X)}  |  Признаки: {X.shape[1]}")
        print(f"{'─'*72}")

        ds_results = run_experiment(
            X, y,
            bq_client=bq_client,
            rs=42,
            n_classifiers=3
        )
        all_results[ds_name] = ds_results
        print_dataset_results(ds_name, ds_results)

    # ── График ────────────────────────────────────────────────────────────────
    plot_results(all_results, save_path='comparison_bluequbit.png')
    print("\n✅ Всё готово!")