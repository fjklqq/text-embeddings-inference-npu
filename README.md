<div align="center">

# Text Embeddings Inference Ascend Plugin

</div>

[![][github-release-shield]][github-release-link]
[![][docker-release-shield]][docker-release-link]
[![][docker-size-shield]][docker-release-link]

## Get Started

### Build

* 参考[TEI适配昇腾环境及接入多种模型后端（MindIE Torch与ATB）整体方案介绍](https://www.hiascend.com/document/detail/zh/mindie/100/mindieservice/Thirdpartyservitization/mindie_openthird_0028.html)
* [制作MindIE镜像](https://www.hiascend.com/document/detail/zh/mindie/100/envdeployment/instg/mindie_instg_0023.html)

```
docker build . -f Dockerfile-cann
```

### Usage
### Torch 后端 (默认)

```bash
TEI_NPU_BACKEND=torch text-embeddings-inference --model-id $model
```

### MindIE Torch 后端

参考[选择MindIE Torch作为模型后端](https://www.hiascend.com/document/detail/zh/mindie/100/mindieservice/Thirdpartyservitization/mindie_openthird_0033.html)

```bash
TEI_NPU_BACKEND=mindietorch text-embeddings-inference --model-id $model
```


### MindIE Torch 后端

参考[选择ATB作为模型后端](https://www.hiascend.com/document/detail/zh/mindie/100/mindieservice/Thirdpartyservitization/mindie_openthird_0034.html)

```bash
TEI_NPU_BACKEND=atb TEI_COVER_REMOTE_CODE=true text-embeddings-inference --model-id $model
```



[github-release-shield]: https://img.shields.io/github/v/release/fjklqq/text-embeddings-inference-npu?color=369eff&labelColor=black&logo=github&style=flat-square
[github-release-link]: https://github.com/fjklqq/text-embeddings-inference-npu/releases

[docker-release-link]: https://hub.docker.com/r/fjklqq/text-embeddings-inference
[docker-release-shield]: https://img.shields.io/docker/v/fjklqq/text-embeddings-inference?color=369eff&label=docker&labelColor=black&logo=docker&logoColor=white&style=flat-square
[docker-size-shield]: https://img.shields.io/docker/image-size/fjklqq/text-embeddings-inference?color=369eff&labelColor=black&style=flat-square
