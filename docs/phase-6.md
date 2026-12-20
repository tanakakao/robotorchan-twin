# Phase 6 robotorchan-anomaly連携

## 実行

```bash
python -m pip install .
python -m pip install -r examples/requirements-monitoring.txt
python examples/anomaly_monitoring.py --output anomaly-comparison.csv
```

通常のシミュレーションは引き続き独立して利用できる。
この例はPyPIリリース前の [robotorchan-anomaly 0.2.0候補](https://github.com/tanakakao/robotorchan-anomaly/tree/13f03cda14f3388636d4e3c33cc4991ff4855247)
を固定したGitリビジョンから導入する。scikit-learnとSciPyは各extraを通じてインストールされる。

## 実験の分割と検知

`robotorchan_twin.monitoring.compare_detectors` に正常学習・正常校正・評価の
`ExperimentResult` を渡し、センサIDと軸を指定する。同じ実験から切り出した窓は
同一の分割内に保持する。APIは重複実験IDと分割をまたぐ同一計測波形を拒否し、
故障を含む実験は学習・校正に使えない。異なる試行には独立した乱数を使い、元データを
再利用する場合は実験単位の分割を呼び出し側でも維持する必要がある。

1. 同一のチャネルとサンプリング周波数で、ウォームアップ後の非重複窓を作る。
   公開API `welch_features` からRMSと帯域積分パワーを取り、微小な正の下限を設けて対数化する。
2. 正常学習の最後の完全窓を実験ごとに1つ使って推定する。正常校正も別の実験から1窓ずつ取得し、
   `RankCalibrator` で方式ごとに校正する。閾値推定に評価ラベルを使わない。
3. 評価では各窓の最後の取得サンプルで判定する。実験ごとに新しい `EventTracker` を作り、
   `evaluate_events` で通知開始時刻を故障区間と比較する。同時または連続する故障は1エピソードにまとめる。
   正常露出時間には正常実験の監視部分と故障実験の最初の故障前を使う。
   故障終了後は残留振動があり得るため、該当する警報は未ラベルとして別に記録する。

| 方式 | スコア |
|---|---|
| MAD | `MADDetector` による頑健な偏差 |
| Isolation Forest | scikit-learnの `score_samples` の符号を反転 |
| PCA | `pca_scores` の再構成誤差（SPE） |
| GP | 回転数を入力とした正常時の対数RMS予測と、`gaussian_observation_score` の絶対標準化残差 |

MAD、Isolation Forest、PCAの標準化は学習データだけで行う。
GPは [scikit-learnのGaussianProcessRegressor](https://scikit-learn.org/stable/modules/gaussian_process.html)
に固定RBFカーネルとWhiteKernelを指定する。WhiteKernelを含む予測標準偏差を使い、
別の観測ノイズ分散は加えない。GPが使う波形特徴量は対数RMSで、他の3方式はウェルチ帯域パワーも使う。
遅延を評価するため、センサはソルバーと同じ周波数で計測する。将来のサンプルを参照する
オフライン・ダウンサンプリング済みの計測はこの経路の入力から除く。

## 実行例の結果

正常学習16実験、正常校正24実験、評価14実験（正常2、故障12）。評価は
1,650・2,100 rpmで、故障3種類をそれぞれ低・高の2水準で発生させた。
外力の振幅・位相とセンサノイズは実験ごとに変えた。解析窓は256サンプル（128 ms）、
Welch区間は128サンプル。帯域は15–38、38–55、55–90、90–180 Hz。
種2026での結果を示す。遅延中央値は検知できた故障に対する値。

| センサ | 方式 | 検知 / 故障 | 誤警報 | 遅延中央値（秒） |
|---|---|---:|---:|---:|
| 端部 | MAD | 8 / 12 | 0 | 0.250 |
| 端部 | Isolation Forest | 1 / 12 | 0 | 0.378 |
| 端部 | PCA | 9 / 12 | 0 | 0.250 |
| 端部 | GP | 5 / 12 | 3 | 0.250 |
| ディスク | MAD | 8 / 12 | 0 | 0.250 |
| ディスク | Isolation Forest | 2 / 12 | 0 | 0.314 |
| ディスク | PCA | 11 / 12 | 0 | 0.250 |
| ディスク | GP | 5 / 12 | 3 | 0.250 |

CSVは112行で、センサ位置・回転数・故障深刻度別の検知、誤警報、見逃し、遅延、判定保留を確認できる。
例では各センサ・方式あたり正常露出が約5.46秒と短い。誤警報0件はこの時間内の観測結果である。
検知性能の数値は固定シード・単一の仮想設備・指定した故障と外力に対するもの。
実機や異なる設備への一般化、方式の優位性、長時間運用時の誤警報率は検証範囲外。
