# Phase 1 技術調査と検証

2026-12-18

## 初期実装の選択

CPUで動く [ROSS](https://ross.readthedocs.io/en/v2.3.0/) を回転機械の計算エンジンとし、
GUIなしのPython実験を基本とする。[ROSSのJOSS論文](https://doi.org/10.21105/joss.02120)
は、軸をTimoshenko梁、ディスクを剛体、軸受を剛性・減衰の係数で表現する実装の出発点となる。
既知の加振に対する線形応答と支持条件の比較に、この規模のモデルを採用する。
GUIは [PyVista](https://docs.pyvista.org/getting-started/installation.html) を任意依存とし、
試作のデスクトップ表示にも同じ設備構成と物理節点IDを使う。Phase 5の操作パネルには
PyVistaQt / PySide6によるデスクトップ方式を第一候補とし、配布時の手間を評価してTrameと比較する。

| 技術 | 提供形態・保守状況の確認先 | CPU・OSと計測への適用 |
|---|---|---|
| ROSS | Apache-2.0。Python配布とタグ付き文書がある。[PyPI](https://pypi.org/project/ross-rotordynamics/) | CPU。Linuxで試作を実行。WindowsではCIで確認する。公開APIで節点応答・周波数応答・故障解析を扱える。 |
| NumPy / SciPy | BSD系。Python向けの配布とリリース情報がある。[NumPy](https://numpy.org/install/) / [SciPy](https://scipy.org/install/) | CPU、Windows/Linux。配列・線形系・信号処理に使用。 |
| PyVista / VTK | MIT / BSD系。Python配布と導入ガイドがある。[PyVista](https://github.com/pyvista/pyvista) / [VTK](https://github.com/Kitware/VTK) | Windows/Linux。描画にOpenGLが必要。LinuxのCPU描画で節点選択を検証。 |
| PyVistaQt / Qt | MIT / PySide6はLGPLv3、GPLv3、商用版。公開パッケージと現行Qt文書がある。[PyVistaQt](https://github.com/pyvista/pyvistaqt) / [Qt for Python](https://doc.qt.io/qtforpython-6/) | Windows/Linuxのデスクトップ候補。CPUでの描画はOpenGLバックエンドに依存する。 |
| Trame | Apache-2.0。KitwareのPythonプロジェクト。[Trame](https://github.com/Kitware/trame) | Windows/Linuxのローカルブラウザ候補。Pythonサーバー経由でVTKと連携できる。サーバー描画時はOpenGL環境を確認する。 |
| Project Chrono | BSD系。Python版の配布とソースがある。[PyChrono](https://api.projectchrono.org/pychrono_installation.html) | Windows/LinuxのCPUマルチボディ解析に対応。接触や連結構造が中心のモデルを拡張する際の候補。 |
| OpenModelica | OSMC-PLまたはAGPLv3。OMPython経由で外部のOpenModelicaを操作できる。[OMPython](https://openmodelica.org/free-and-open-source-software/ompython/) / [配布条件](https://openmodelica.org/terms-of-service/) | Windows/LinuxのCPU実行。電気・機械などの複合物理と制御を結ぶ場合の候補。 |
| CalculiX / Code_Aster | GPL系。公式ソース・配布・文書を参照できる。[CalculiX](https://dhondt.de/) / [Code_Aster](https://code-aster.org/en/product/main) | CPU有限要素解析。CalculiXはLinux中心でWindowsポートを要確認。Code_AsterのWindows運用には別配布やWSL等の検討が要る。筐体振動などに適用できるが、メッシュと出力の対応が必要。 |
| NVIDIA Isaac Sim | 配布物の条件はNVIDIAのライセンス文書を参照。Python APIとインストール文書がある。[要件](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) / [ライセンス](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-faq.html) | Windows/Linux。NVIDIA GPUを前提とした3D環境。将来の仮想環境候補。 |

本パッケージのコードはMITで提供し、依存パッケージは個別にインストールする。
ディスクの幾何入力はROSSの公開コンストラクタに渡す。描画はROSSの要素を参照する。
GUI候補のQtや外部ソルバーを同梱する配布形態については、採用時に該当条件を確認する。
ROSS 2.3.0が登録するPlotlyテンプレートの項目がPlotly 7で削除されているため、
現時点ではROSSを2.3系列、Plotlyを7未満とする。ROSSの間接依存ccpがREFPROP未導入を
通知する場合がある。試作の振動計算には熱物性モデルを使用せず、REFPROPなしで試験を実行した。

## 計算と観測の対応

試作は外径45 mm・全長0.8 mの鋼製軸（4要素、5節点）、節点2の剛体ディスク、
節点0・4の減衰付き異方性支持を使う。回転軸方向を世界座標のzとし、x/yを横振動とする。
回転数はrpmで受け取り、ROSSにはrad/sで渡す。時間は秒、変位はm、加速度はm/s²とする。

一定回転速度の公開API [Rotor.run_time_response](https://ross.readthedocs.io/en/v2.3.0/references/generated/rotor/ross.Rotor.run_time_response.html)
で変位と状態履歴を計算する。状態履歴後半の速度と、公開APIの質量M、剛性K、減衰C、
ジャイロ行列Gを使い、M a = F − K q − (C + Ω G) v を解いて加速度を求める。
変位の差分は使わない。ゼロ初期条件・等間隔時刻・受動線形軸受の範囲で検証した。
速度変化、非線形状態、周波数依存軸受の広帯域応答は今後別に検証する。

描画マーカーから得る節点IDをROSSの要素が公開する自由度マッピングに渡す。
マーカーは選択しやすい位置に表示し、観測は対応する軸中心節点の並進応答とする。
軸受近傍の軸節点の応答は、筐体に取り付けたセンサの応答とは物理的に異なる。
筐体振動には支持構造・筐体の自由度と、センサ取付点への対応が必要になる。
初期モデルにおける駆動は、指定した回転速度で表現する。

## 実測した数値検証

Linux x86-64、Python 3.12、ROSS 2.3.0、NumPy 2.5.5、SciPy 1.18.1、
PyVista 0.49.3、VTK 9.7.2で検証した。試作CLIは、節点2のxに振幅1 N・30 Hzの加振を
与えた2秒間の波形をCSVに保存し、x方向加速度のRMSは0.03654 m/s²だった。

下表の回帰試験では、節点2へ1 Nの回転加振を与え、1,800 rpmで計算した。
最後の0.5秒を、ROSSの周波数応答から得た定常加速度と比較した。誤差は相対L2。
同一設備モデルの別計算法との照合であり、設備実測に対する精度は未評価。

| 入力時間刻み | 節点0 x | 節点2 x | 節点2 y |
|---|---:|---:|---:|
| 1/2000 s | 0.2523% | 0.1832% | 0.1502% |
| 1/4000 s | 0.1152% | 0.0416% | 0.0345% |
| 1/8000 s | 0.0020% | 0.0116% | 0.0095% |

ゼロ入力、初期瞬間の力の釣り合い、不正な節点と方向、非等間隔時刻も試験した。
VTKのヘッドレス描画では、画面に投影した節点2のマーカーを実際のポイントピッカーで
選択し、コールバックの節点IDが2であることを確認した。WindowsのGUI手動操作は未検証。

## 後続フェーズへの接続

- Phase 2は一定回転の線形設備モデルと既知外力から拡張し、時間応答と周波数応答を確認する。
- Phase 3は物理計算の時刻とセンサのサンプリングを別に保持する。間引く場合はアンチエイリアスを評価する。
- Phase 4の候補は [ROSSアンバランス解析](https://ross.readthedocs.io/en/v2.3.0/references/generated/rotor/ross.Rotor.run_unbalance_response.html)、
  [ミスアライメント解析](https://ross.readthedocs.io/en/v2.3.0/references/generated/rotor/ross.Rotor.run_misalignment.html)、
  軸受係数の変更。定常周波数応答と区間付き故障の時間応答は別途照合する。
- Phase 6では [robotorchan-anomaly](https://github.com/tanakakao/robotorchan-anomaly) の
  [welch_features](https://github.com/tanakakao/robotorchan-anomaly/blob/main/docs/temporal-monitoring.md)、
  MADDetector、RankCalibrator、EventTracker、evaluate_eventsを呼ぶ。
  窓の分割元となる実験ID単位で正常学習・正常校正・評価を分け、故障区間は評価時に参照する。
- Phase 7では [robotorchan](https://github.com/tanakakao/robotorchan) の公開Study APIを使う。
  節点IDと方向の有限候補に対し、同一の実験予算でランダム探索と比較する。
  最適化に使った故障シナリオと最終評価シナリオを分ける。

計測と連携の実装はこれらのフェーズで行う。Phase 1の対象は一定回転の物理試作と基盤である。
