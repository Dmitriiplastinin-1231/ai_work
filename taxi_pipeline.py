"""Прогноз длительности поездки такси в Нью-Йорке.

Скачивает данные, чистит, считает фичи, обучает модели, сохраняет графики
и финальную модель. Запуск:

    python taxi_pipeline.py

При первом запуске данные подкачаются в data/ автоматически.
"""
import json
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import joblib
import category_encoders as ce
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ---------- настройки ----------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
IMG_DIR = ROOT / 'docs' / 'pptx_assets_taxi'
MODELS_DIR = ROOT / 'models'
for d in (DATA_DIR, IMG_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / 'yellow_tripdata_2016-06.parquet'
ZONE_FILE = DATA_DIR / 'taxi_zone_lookup.csv'

URL_DATA = 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2016-06.parquet'
URL_ZONE = 'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv'

SAMPLE_SIZE = 1_000_000
RANDOM_STATE = 42

sns.set_theme(style='whitegrid', font_scale=0.9)
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['font.family'] = 'DejaVu Sans'


# ---------- 1. данные ----------

def download_if_missing():
    if not DATA_FILE.exists():
        print('Качаю набор данных...')
        urllib.request.urlretrieve(URL_DATA, DATA_FILE)
    if not ZONE_FILE.exists():
        urllib.request.urlretrieve(URL_ZONE, ZONE_FILE)


def load_raw():
    df = pd.read_parquet(DATA_FILE)
    zones = pd.read_csv(ZONE_FILE)
    return df, zones


def clean(df_raw):
    """Базовая чистка: считаем длительность и убираем мусор."""
    df = df_raw.copy()

    # длительность в секундах
    df['duration'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds()

    # оставляем только адекватные поездки
    before = len(df)
    df = df[(df['duration'] >= 60) & (df['duration'] <= 3 * 3600)]
    df = df[(df['trip_distance'] > 0.1) & (df['trip_distance'] < 100)]
    df = df[df['passenger_count'].between(1, 6)]
    df = df[df['PULocationID'].between(1, 263)]
    df = df[df['DOLocationID'].between(1, 263)]

    # фильтр физически невозможной скорости
    speed = df['trip_distance'] / (df['duration'] / 3600.0)
    df = df[(speed >= 1) & (speed <= 80)]

    # оставляем только в пределах июня 2016 (изредка попадаются другие даты)
    df = df[df['tpep_pickup_datetime'].dt.month == 6]
    df = df[df['tpep_pickup_datetime'].dt.year == 2016]

    df = df.drop_duplicates()
    df = df.reset_index(drop=True)

    after = len(df)
    print(f'Чистка: {before:,} -> {after:,} строк (удалили {before - after:,})')
    return df


def make_features(df):
    """Добавляем временные и производные признаки."""
    df = df.copy()
    pu = df['tpep_pickup_datetime']
    df['pickup_hour'] = pu.dt.hour
    df['pickup_dayofweek'] = pu.dt.dayofweek
    df['pickup_day'] = pu.dt.day
    df['is_weekend'] = df['pickup_dayofweek'].isin([5, 6]).astype(int)
    df['is_rush_hour'] = df['pickup_hour'].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    df['is_night'] = df['pickup_hour'].isin([0, 1, 2, 3, 4, 5]).astype(int)
    df['log_distance'] = np.log1p(df['trip_distance'])
    df['same_zone'] = (df['PULocationID'] == df['DOLocationID']).astype(int)
    df['store_and_fwd_flag'] = (df['store_and_fwd_flag'] == 'Y').astype(int)
    return df


# ---------- 2. EDA + графики ----------

def save_charts(df, zones):
    """Сохраняет 8 графиков для отчёта и презентации."""
    print('Рисую графики...')

    # 1. распределение длительности (в минутах)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=160)
    minutes = df['duration'] / 60
    minutes_clip = minutes[minutes <= 60]  # отрезаем длинный хвост
    ax.hist(minutes_clip, bins=60, color='#4c72b0', edgecolor='white', linewidth=0.4)
    ax.axvline(minutes.median(), color='#c44e52', ls='--', lw=1.2,
               label=f'медиана = {minutes.median():.1f} мин')
    ax.set_xlabel('длительность поездки, минут')
    ax.set_ylabel('число поездок')
    ax.set_title('Сколько длятся поездки')
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'duration_hist.png')
    plt.close(fig)

    # 2. средняя длительность по часу суток
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=160)
    by_hour = df.groupby('pickup_hour')['duration'].mean() / 60
    ax.plot(by_hour.index, by_hour.values, marker='o', color='#c44e52', lw=2)
    for h in [8, 9, 17, 18]:
        ax.axvspan(h - 0.5, h + 0.5, alpha=0.08, color='#c44e52')
    ax.set_xlabel('час посадки')
    ax.set_ylabel('средняя длительность, минут')
    ax.set_title('Длительность по часу суток')
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'duration_by_hour.png')
    plt.close(fig)

    # 3. средняя длительность по дню недели
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=160)
    dow_ru = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    by_dow = df.groupby('pickup_dayofweek')['duration'].mean() / 60
    colors = ['#4c72b0'] * 5 + ['#dd8452'] * 2
    bars = ax.bar(range(7), by_dow.values, color=colors)
    ax.set_xticks(range(7))
    ax.set_xticklabels(dow_ru)
    ax.set_ylabel('средняя длительность, минут')
    ax.set_title('Длительность по дню недели')
    for bar, v in zip(bars, by_dow.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1,
                f'{v:.1f}', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'duration_by_weekday.png')
    plt.close(fig)

    # 4. длительность vs расстояние (hexbin)
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=160)
    sub = df.sample(min(200_000, len(df)), random_state=RANDOM_STATE)
    hb = ax.hexbin(sub['trip_distance'], sub['duration'] / 60,
                   gridsize=50, cmap='Blues', mincnt=10,
                   extent=(0, 20, 0, 60))
    ax.set_xlabel('расстояние, миль')
    ax.set_ylabel('длительность, минут')
    ax.set_title('Длительность и расстояние поездки')
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label('число поездок')
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'duration_vs_distance.png')
    plt.close(fig)

    # 5. топ-10 пикап-зон со средней длительностью
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    top_pu = df['PULocationID'].value_counts().head(10).index
    sub = df[df['PULocationID'].isin(top_pu)]
    agg = sub.groupby('PULocationID')['duration'].mean().loc[top_pu] / 60
    zone_names = zones.set_index('LocationID')['Zone'].to_dict()
    labels = [f"{zid}: {zone_names.get(zid, '?')[:30]}" for zid in agg.index]
    order = np.argsort(agg.values)
    ax.barh([labels[i] for i in order], agg.values[order], color='#4c72b0')
    ax.set_xlabel('средняя длительность, минут')
    ax.set_title('Топ-10 районов посадки')
    for i, v in enumerate(agg.values[order]):
        ax.text(v + 0.1, i, f'{v:.1f}', va='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'top_zones.png')
    plt.close(fig)


def save_model_charts(results, importance, residuals):
    """Графики моделей и остатков (после обучения)."""

    # 6. сравнение моделей по RMSE
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=160)
    items = sorted(results.items(), key=lambda x: -x[1]['rmse_cv'])
    names_ru = {
        'Dummy': 'Среднее по выборке',
        'Ridge': 'Линейная регрессия',
        'kNN': 'k ближайших соседей',
        'DecisionTree': 'Решающее дерево',
        'RandomForest': 'Случайный лес',
        'HistGB': 'Градиентный бустинг',
    }
    names = [names_ru[k] for k, _ in items]
    rmses = [v['rmse_cv'] for _, v in items]
    colors = ['#999999', '#4c72b0', '#55a868', '#8172b3', '#dd8452', '#c44e52']
    bars = ax.barh(names, rmses, color=colors)
    ax.set_xlabel('RMSE, секунд (меньше — лучше)')
    ax.set_title('Сравнение моделей (5-фолдовая кросс-валидация)')
    for bar, v in zip(bars, rmses):
        ax.text(v + max(rmses) * 0.005, bar.get_y() + bar.get_height() / 2,
                f'{v:.0f}', va='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'models.png')
    plt.close(fig)

    # 7. важности признаков
    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=160)
    importance_ru = {
        'trip_distance': 'расстояние поездки',
        'log_distance': 'логарифм расстояния',
        'PULocationID': 'район посадки',
        'DOLocationID': 'район высадки',
        'pickup_hour': 'час посадки',
        'pickup_dayofweek': 'день недели',
        'pickup_day': 'день месяца',
        'passenger_count': 'число пассажиров',
        'is_weekend': 'выходной',
        'is_rush_hour': 'час пик',
        'is_night': 'ночь',
        'same_zone': 'та же зона',
        'VendorID': 'код перевозчика',
        'RatecodeID': 'тип тарифа',
        'store_and_fwd_flag': 'офлайн-передача',
        'payment_type': 'способ оплаты',
    }
    ser = importance.sort_values(ascending=False).head(10)
    ser.index = [importance_ru.get(x, x) for x in ser.index]
    ser.iloc[::-1].plot(kind='barh', ax=ax, color='#4c72b0')
    ax.set_xlabel('падение качества RMSE\nпри перетасовке признака, секунд')
    ax.set_ylabel('')
    ax.set_title('Значимость признаков (топ-10)')
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'importance.png')
    plt.close(fig)

    # 8. остатки финальной модели
    fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=160)
    res_clip = residuals[(residuals > -800) & (residuals < 800)]
    ax.hist(res_clip, bins=60, color='#4c72b0', edgecolor='white', linewidth=0.4)
    ax.axvline(0, color='#c44e52', ls='--', lw=1.2, label='нулевая ошибка')
    mae = np.abs(residuals).mean()
    ax.axvline(mae, color='gray', ls=':', lw=1, alpha=0.7)
    ax.axvline(-mae, color='gray', ls=':', lw=1, alpha=0.7,
               label=f'± MAE = {mae:.0f} с')
    ax.set_xlabel('ошибка предсказания (предсказали - факт), секунд')
    ax.set_ylabel('число поездок')
    ax.set_title('Распределение ошибок финальной модели')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'residuals.png')
    plt.close(fig)


# ---------- 3. модели ----------

FEATURES = [
    'trip_distance', 'log_distance',
    'passenger_count',
    'pickup_hour', 'pickup_dayofweek', 'pickup_day',
    'is_weekend', 'is_rush_hour', 'is_night',
    'same_zone',
    'PULocationID', 'DOLocationID',
    'VendorID', 'RatecodeID',
    'store_and_fwd_flag', 'payment_type',
]
TARGET = 'duration'


def cv_rmse(model, X, y, cv):
    scores = cross_val_score(model, X, y, cv=cv,
                             scoring='neg_root_mean_squared_error', n_jobs=-1)
    return -scores.mean(), scores.std()


def train_all(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # target encoding для высококардинальных зон
    te = ce.TargetEncoder(cols=['PULocationID', 'DOLocationID'], smoothing=10)
    X_train_te = te.fit_transform(X_train, y_train)
    X_test_te = te.transform(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    # 1. baseline
    print('Обучаю: Dummy(mean)')
    m = DummyRegressor(strategy='mean')
    rmse, std = cv_rmse(m, X_train_te, y_train, cv)
    m.fit(X_train_te, y_train)
    results['Dummy'] = {'model': m, 'rmse_cv': rmse, 'rmse_std': std}

    # 2. линейка с шкалированием
    print('Обучаю: Ridge')
    ridge = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0, random_state=RANDOM_STATE)),
    ])
    rmse, std = cv_rmse(ridge, X_train_te, y_train, cv)
    ridge.fit(X_train_te, y_train)
    results['Ridge'] = {'model': ridge, 'rmse_cv': rmse, 'rmse_std': std}

    # 3. kNN на сабсэмпле — на полном долго
    print('Обучаю: kNN (на сабсэмпле 30k)')
    knn = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=30, n_jobs=-1)),
    ])
    sub_idx = X_train_te.sample(30_000, random_state=RANDOM_STATE).index
    rmse, std = cv_rmse(knn, X_train_te.loc[sub_idx], y_train.loc[sub_idx], cv)
    knn.fit(X_train_te.loc[sub_idx], y_train.loc[sub_idx])
    results['kNN'] = {'model': knn, 'rmse_cv': rmse, 'rmse_std': std}

    # 4. одно дерево
    print('Обучаю: DecisionTree')
    tree = DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE)
    rmse, std = cv_rmse(tree, X_train_te, y_train, cv)
    tree.fit(X_train_te, y_train)
    results['DecisionTree'] = {'model': tree, 'rmse_cv': rmse, 'rmse_std': std}

    # 5. случайный лес
    print('Обучаю: RandomForest')
    rf = RandomForestRegressor(n_estimators=120, max_depth=18,
                               min_samples_leaf=20,
                               n_jobs=-1, random_state=RANDOM_STATE)
    rmse, std = cv_rmse(rf, X_train_te, y_train, cv)
    rf.fit(X_train_te, y_train)
    results['RandomForest'] = {'model': rf, 'rmse_cv': rmse, 'rmse_std': std}

    # 6. бустинг — финальная модель
    print('Обучаю: HistGradientBoosting')
    hgb = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=8,
        random_state=RANDOM_STATE,
    )
    rmse, std = cv_rmse(hgb, X_train_te, y_train, cv)
    hgb.fit(X_train_te, y_train)
    results['HistGB'] = {'model': hgb, 'rmse_cv': rmse, 'rmse_std': std}

    # метрики на тесте
    for name, info in results.items():
        pred = info['model'].predict(X_test_te)
        info['rmse_test'] = float(np.sqrt(mean_squared_error(y_test, pred)))
        info['mae_test'] = float(mean_absolute_error(y_test, pred))
        info['r2_test'] = float(r2_score(y_test, pred))

    # permutation importance на бустинге
    print('Считаю значимость признаков...')
    sub_idx = X_test_te.sample(min(20_000, len(X_test_te)),
                               random_state=RANDOM_STATE).index
    imp = permutation_importance(
        hgb, X_test_te.loc[sub_idx], y_test.loc[sub_idx],
        scoring='neg_root_mean_squared_error',
        n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1,
    )
    # imp.importances_mean = score_original - score_permuted; для neg_RMSE
    # это означает: положительное значение = признак важен (без него ошибка растёт).
    importance = pd.Series(imp.importances_mean, index=X_test_te.columns)

    residuals = hgb.predict(X_test_te) - y_test.values

    # сохраняем артефакты для генераторов
    joblib.dump({'pipeline': hgb, 'encoder': te,
                 'features': FEATURES}, MODELS_DIR / 'final_model.pkl')
    joblib.dump({'X_test': X_test_te, 'y_test': y_test}, MODELS_DIR / '_split.pkl')
    joblib.dump(results['Ridge']['model'], MODELS_DIR / '_ridge.pkl')
    joblib.dump(results['RandomForest']['model'], MODELS_DIR / '_rf.pkl')
    joblib.dump(results['HistGB']['model'], MODELS_DIR / '_hgb.pkl')

    return results, importance, residuals, len(X_train), len(X_test)


# ---------- 4. main ----------

def main():
    download_if_missing()
    df_raw, zones = load_raw()
    n_raw = len(df_raw)
    print(f'Сырых строк: {n_raw:,}')

    df = clean(df_raw)

    # для тренировки берём случайную выборку, иначе RF и kNN неподъёмные
    if len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f'Случайная выборка для обучения: {len(df):,} строк')

    df = make_features(df)

    save_charts(df, zones)
    results, importance, residuals, n_train, n_test = train_all(df)
    save_model_charts(results, importance, residuals)

    metrics = {
        'n_raw': n_raw,
        'n_after_clean': len(df),
        'n_train': n_train,
        'n_test': n_test,
        'sample_size': SAMPLE_SIZE,
        'median_duration_min': float(df['duration'].median() / 60),
        'mean_duration_min': float(df['duration'].mean() / 60),
        'cancel_share': None,
        'models': {
            name: {
                'rmse_cv': float(info['rmse_cv']),
                'rmse_std': float(info['rmse_std']),
                'rmse_test': float(info['rmse_test']),
                'mae_test': float(info['mae_test']),
                'r2_test': float(info['r2_test']),
            }
            for name, info in results.items()
        },
        'top_importance': {k: float(v) for k, v in
                           importance.sort_values(ascending=False).head(10).items()},
    }
    with open(MODELS_DIR / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print()
    print('Итог по моделям (RMSE на тесте, секунд):')
    for name, info in sorted(results.items(), key=lambda x: x[1]['rmse_test']):
        print(f'  {name:<14} RMSE = {info["rmse_test"]:>6.1f}, '
              f'MAE = {info["mae_test"]:>6.1f}, R2 = {info["r2_test"]:.3f}')


if __name__ == '__main__':
    main()
