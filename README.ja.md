# 銀河スペクトルの拡散モデル

[English](README.md) · 日本語

1次元の銀河スペクトルで無条件拡散モデルを学習し、同じ波長グリッド上で新しいスペクトルを生成します。モデルには1D U-Netを使い、既定の波長ビン数は4,000です。

## インストール

Python 3.12を使います。リポジトリのルートで仮想環境を作成します。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 入力データの準備

形状が `(N, L)` または `(N, 1, L)` のNumPy `.npy` 配列を用意します。各行は有限値のみとし、`[0, 1]` に正規化し、同じ波長グリッドにそろえます。波長グリッドと正規化の設定はデータと一緒に保存してください。モデルが扱うのはフラックス値です。波長・マスク・逆分散は推定しません。前処理や学習を行う前に銀河単位で分割し、学習用の配列だけを渡します。

## 学習と生成

```sh
python diffusion.py train --data data/train.npy --output results --steps 10000
python diffusion.py sample --checkpoint results/model-latest.pt --output samples/spectra.npy --count 16
```

生成したスペクトルは形状 `(count, L)` のfloat32配列として保存されます。出力には新しいファイル名を指定します。生成時は既定で指数移動平均の重みを使い、DDIMを最大250ステップ実行します。完全なDDPMサンプリングでは学習時と同じステップ数を使います。

学習を再開するには、チェックポイントと、再開後の累計オプティマイザーステップ数を指定します。初回にモデルサイズ、幅、タイムステップ数の既定値を変更した場合は、同じ値を指定してください。

```sh
python diffusion.py train --data data/train.npy --output results \
  --resume results/model-latest.pt --steps 20000
```

CUDAが使える環境ではCUDAを、ほかの環境ではCPUを使います。波長グリッドの長さを変えるには8の倍数を `--size L` で指定します。CUDAで混合精度を使うには `--amp` を指定します。全引数は `python diffusion.py train --help` または `python diffusion.py sample --help` で確認できます。

## コードの出典

Phil Wangの [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) を基に、当初の実験で使ったバージョンに固定しています。同梱していたコピーはリポジトリの履歴にあり、[MITライセンス表記](THIRD_PARTY_LICENSE.txt) も残しています。当初のデータとチェックポイントは確認できていません。現在の実行入口は [diffusion.py](diffusion.py) です。
