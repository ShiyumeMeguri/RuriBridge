# RuriBridge

Blender、Substance 3D Painter 和 Cascadeur 的本机桥接插件。内容走桥接会话，接收端不需要读取发送端的素材路径。

## 保留的功能

- **Blender → Painter：** 更新可见网格，传输渲染 UV、材质名、着色器参数和贴图。
- **Painter → Blender：** 拉取全部或选中 Texture Set 的材质，也可单独拉取选中图层；支持按通道绑定贴图。
- **Painter 单图导入：** 从 Blender 拉取单张静态贴图，作为选中图层的参考填充或遮罩。支持内嵌和已加载的图像；没有任何像素时需在 Blender 重新链接。
- **Blender ↔ Cascadeur：** 传输骨架和动画。返回动画写到同名骨骼，不做跨骨架重定向。

## 更新网格

Painter 使用原生的保留笔触模式更新网格。已有项目的坐标基准必须匹配；如果更新会丢弃有图层的 Texture Set，插件会拒绝更新，可先在桥接表中绑定对应的 Blender 材质。旧项目依赖旧版自定义绘制布局时，桥接不会重载网格或迁移绘制数据。

程序不会重定向 UV 或骨骼、跨 Texture Set 搬运绘制数据、镜像绘制、批量重绘，也不直接编辑 SPP 文件。

## 安装与调试

- Blender：把仓库作为插件启用，在 3D 视图的侧栏打开 **RuriBridge**。
- Painter：用桥接安装命令安装到用户 Python 插件目录，在 **Python → RuriBridge** 中打开面板。
- Cascadeur：用桥接安装命令装入命令目录。Blender 的 RuriBridge 侧栏提供发送与拉取动画。

在仓库的父目录运行：

    python -m RuriBridge.Kernel.cli install --help
    python -m RuriBridge.Kernel.cli status
    python -m RuriBridge.Kernel.cli verify-mesh

更新本版本后，请重载所有参与桥接的应用插件。未保存的 Blender 工程接收到的贴图存放在本机 RuriBridge 的 UnsavedTextures 缓存。
