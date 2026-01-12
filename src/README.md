# 首先需要外网使用earth2studio下载文件到~/.cache/earth2studio文件夹，里面有模型和数据集

# 其次使用

```
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

```
安装相应包

# 文件说明

- src
    - training
        -train.py  模型训练文件
    - agent.py  RL+Weather文件
    - config.py 配置文件
    - environment.py  RL环境文件
    - networks.py  RL网络
    - replay_buffer.py  经验池
    
需要将下面code添加到webear.py

```
# ./ray run ./config
# export https_proxy=http://127.0.0.1:10808 
# export http_proxy=http://127.0.0.1:10808

# bash <(wget -qO- https://xuanyuan.cloud/docker.sh)
# sudo docker load -i my-python-env.tar
# sudo apt-get update
# sudo apt-get install -y nvidia-container-toolkit
# sudo systemctl restart docker

# sudo vim /etc/docker/daemon.json
``` {
    "default-runtime": "nvidia",
    "runtimes": {
        "nvidia": {
            "path": "/usr/bin/nvidia-container-runtime",
            "runtimeArgs": []
        }
    }
}
```
# sudo docker run -it --rm --gpus all my-python-env:latest bash
# chmod +x ./xray 


```
