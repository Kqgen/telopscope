# telopscope

画像の中のテロップ（字幕・キャプション）の書き方を推定し、JSON・CSS・SVG に書き出します。

![telopscope: 合成した 4 種のテロップ（左）と、推定した値から to_svg() で描き直してブラウザで表示した物（右）](docs/hero.png)

左は OFL のフォントで描いた合成のテロップです。右は telopscope が推定した値から書き出した SVG を、同じ背景の上でブラウザに表示した物です。右側の各画像の下にある灰色の文字は `analyze()` が出した主な値です。`rmse` は telopscope 自身が出す当てはまりの誤差（0〜255）です。

## 機能

指定した範囲から、次を推定します。

- 塗り色とグラデーション
- 複数層の縁取り。塗りから `max_dist = 60` px までたどります（`telopscope.layers.decompose_candidates`）
- 光彩
- 影
- 背景プレート
- 渡したフォント群の中から近い書体

JSON・CSS・SVG に書き出します。

推定は、候補の書き方で描いた形を画像と比べて行います。結果の `rmse`（0〜255）は、推定が画像をどれだけ説明できているかを表します。おおよそ 21 を超える時は、推定を信用できません。

## インストール

```bash
pip install "telopscope @ git+https://github.com/Kqgen/telopscope"
```

Python 3.10 以降が必要です。GPU（CUDA）での高速化は任意です。

```bash
pip install "telopscope[gpu] @ git+https://github.com/Kqgen/telopscope"
```

`torch` が無い時、または `TELOPSCOPE_GPU=0` の時は CPU で動きます。

## Python

```python
from telopscope import analyze

result = analyze(
    "frame.png",
    region=(120, 860, 1800, 1010),  # x0, y0, x1, y1
    text="サンプル",
    font_dirs=["./fonts"],
)

result.to_json("style.json")
result.to_css("style.css")
result.to_svg("style.svg", text="サンプル")
```

`region` は、テロップを少し余白を付けて囲む範囲です。書体の照合は `text` を渡した時だけ行います。`font_dirs` を省くと、OS に入っているフォントと、`TELOPSCOPE_FONT_DIRS`（`os.pathsep` 区切り）のフォルダのフォントを使います。

## CLI

```bash
telopscope analyze frame.png --region 120,860,1800,1010 --text サンプル --font-dir ./fonts --out style.json --css style.css --svg style.svg
```

進み具合は stderr に英語で出ます（`--quiet` で出さない）。日本語にする時は `TELOPSCOPE_LANG=ja` を付けます。出力は UTF-8 です。

## 出力

| 形式 | 中身 |
|---|---|
| JSON | `fill`、`borders`（外側から内側へ。`width` は px、`color`）、`shadow`、`glow`、`glow_outer`、`extrude`、`bevel`、`inner_shadow`、`gloss`、`plate`、`fonts`（近い順）、`rmse` |
| CSS | 規則 1 つ。フォント、塗り（`color` か `linear-gradient`）、一番外の縁を `paint-order` 付きの `-webkit-text-stroke`、光彩と影を `text-shadow`、背景プレートを背景で表します。縁の全部の層は `--telopscope-stroke-<n>-width` / `-color` にも書きます |
| SVG | 一番外の縁から塗りまでを重ねた `<text>` 要素と、光彩・影・背景プレート。字形は SVG を表示するプログラムのフォントで描かれます |

![telopscope: 入力、層のマスク、書き出した JSON](docs/layers.png)

## 制限

- 画像の中の文字は読み取りません（OCR はありません）。書体を照合する時は `text` を渡してください。
- 1 回の呼び出しで 1 行のテロップを扱うのが最も確実です。
- 1 回の呼び出しは、大きさと効果によって CPU で数秒から数分かかります。
- 強い光彩の下にある細い単色の縁は光彩の一部として読まれ、縁としては返りません（上の画像のネオンの行。入力には光彩の内側に細い水色の縁がありますが、結果に縁はありません）。一番明るい所が白く飛ぶほど強い光彩は、入力より広がりが狭く、明るい芯が太く出ます。光彩は、外形を広げてぼかした物（不透明度は最大 1）として当てはめるためです。
- CSS の `linear-gradient` は字でなく要素の行の箱に掛かるので、縦のグラデの明るい両端が一部、字の外に出ます。SVG は、結果に書かれたフォントのファイルが読める時、グラデを字の範囲に合わせて掛けます。

## このライブラリについて

telopscope は、参考動画から編集スタイルを学び、別の素材で再現してパネルで手直しできるデスクトップアプリ「Lumivid」から切り出したライブラリです。https://lumivid.jp

個人開発者が開発しています。

## ライセンス

MIT です。`tests/fonts/` のフォントはテストだけで使い、パッケージには含めません。これらのフォントは SIL Open Font License です（同じ場所の `*-OFL.txt` を参照してください）。
