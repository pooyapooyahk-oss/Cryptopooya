#!/bin/bash
# One-shot installer for an Ubuntu server: installs, starts, and keeps the app running 24/7 (auto-restart + start on boot)
set -e
cd "$(dirname "$0")"; D="$PWD"
sudo apt-get update -y && sudo apt-get install -y python3-venv curl
python3 -m venv venv && ./venv/bin/pip install -q -r requirements.txt
read -rp "Choose a password for the site: " PW
sudo tee /etc/systemd/system/lab.service >/dev/null <<UNIT
[Unit]
Description=Pooya Crypto Lab
After=network-online.target
[Service]
User=$USER
WorkingDirectory=$D
Environment="APP_PASSWORD=$PW"
Environment="LAB_DATA=$D/lab_data"
ExecStart=$D/venv/bin/gunicorn -w 1 --threads 8 --timeout 300 -b 0.0.0.0:8000 app:app
Restart=always
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload && sudo systemctl enable --now lab
sudo iptables -I INPUT 6 -p tcp --dport 8000 -j ACCEPT || true
sudo netfilter-persistent save 2>/dev/null || true
echo; echo "DONE -> open  http://$(curl -s ifconfig.me):8000   (any username, your password)"
