#!/bin/bash
# Runs once at first boot. Output is saved in /var/log/user-data.log
exec > /var/log/user-data.log 2>&1
set -eux

# 2 GB swap so that the Docker build does not run out of memory
fallocate -l 2G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile

apt-get update -y
apt-get install -y docker.io git
systemctl enable --now docker

git clone ${repo_url} /opt/app
cd /opt/app
docker build -t image-classifier .
docker run -d --restart unless-stopped --name ml-app -p 8000:8000 image-classifier
