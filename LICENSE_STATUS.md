# 许可状态：GNU GPLv3（GPL-3.0）

经团队确认，本项目自身源码已采用 **GNU General Public License v3.0（GPLv3）** 开源发布，完整协议文本见根目录 [LICENSE](LICENSE)。

## 选型说明

- 工程直接导入并使用 [piper-tts](https://github.com/OHF-Voice/piper1-gpl)（`1.5.0`，GPLv3），选用 GPLv3 可确保项目代码与上游语音合成软件保持明确的许可兼容性。
- 仓库仅分发团队编排代码与界面源码，不包含任何基础模型权重、音色权重或官方比赛数据。

## 第三方组件与权重边界

- 第三方组件始终适用其自身条款，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 `docs/licenses/`。
- **特别提示**：GPLv3 适用于本工程源码及 Piper 软件本身，不替代第三方模型权重、音色模型及其训练数据的独立许可条款（如 `en_US-lessac-medium` 音色数据条款）。使用者自行下载并分发权重时，请独立核对对应模型卡与许可证。
