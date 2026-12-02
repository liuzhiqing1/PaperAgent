"""Configure a local environment, start PaperAgent, and open its web UI."""

import argparse
import getpass
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import venv
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ENV = ROOT / '.venvs' / 'paperagent'
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def prepare_environment():
    if sys.version_info < (3, 11):  # noqa: UP036 - launcher may run before environment setup
        raise RuntimeError('请先安装 Python 3.11 或更新版本。')
    if not PYTHON.exists():
        print('正在创建项目 Python 环境……', flush=True)
        venv.EnvBuilder(with_pip=True, prompt='paperagent').create(ENV)
    requirements = ROOT / 'requirements.txt'
    fingerprint = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = ENV / '.web-requirements'
    if not marker.exists() or marker.read_text() != fingerprint:
        print('正在检查并安装项目依赖；首次安装需要下载模型运行库。', flush=True)
        subprocess.run([str(PYTHON), '-m', 'pip', 'install', '-r', str(requirements)], check=True)
        marker.write_text(fingerprint)
    if Path(sys.prefix).resolve() != ENV.resolve():
        os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])


def configure_key():
    from config import load_config
    from providers import get_api_key

    if get_api_key('deepseek', load_config()):
        return
    print('首次配置：请输入 DeepSeek API 密钥，输入时不会显示。')
    key = getpass.getpass('DeepSeek API Key: ').strip()
    if not key or any(char in key for char in '\r\n\"\''):
        raise ValueError('密钥不能为空，也不能包含换行或引号。')
    path = ROOT / '.env'
    lines = path.read_text(encoding='utf-8').splitlines() if path.exists() else []
    lines = [line for line in lines if line.strip().removeprefix('export ').split('=', 1)[0].strip() != 'DEEPSEEK_API_KEY']
    lines.append(f'DEEPSEEK_API_KEY={key}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if os.name != 'nt':
        path.chmod(0o600)
    os.environ['DEEPSEEK_API_KEY'] = key
    print('密钥已保存在项目 .env 中。')


def service_ready(url):
    try:
        with urlopen(url + '/api/status', timeout=1) as response:
            status = json.load(response)
        return all(field in status for field in ('model', 'api_key_ready', 'corpus_status', 'paper_count'))
    except (URLError, TimeoutError, ValueError):
        return False


def open_page(url):
    print(f'正在打开网页：{url}', flush=True)
    if hasattr(os, 'uname') and 'microsoft' in os.uname().release.lower():
        subprocess.run(['powershell.exe', '-NoProfile', '-Command', 'Start-Process', url], check=True)
    elif not webbrowser.open(url):
        print(f'系统未找到默认浏览器，请手动打开 {url}')


def main():
    parser = argparse.ArgumentParser(description='一键配置并打开 PaperAgent 网页（DeepSeek）')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口必须在 1～65535 之间')
    os.chdir(ROOT)
    url = f'http://127.0.0.1:{args.port}'
    if service_ready(url):
        print('PaperAgent 已在运行，直接打开现有服务。')
        open_page(url)
        return
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', args.port))
        except OSError as exc:
            raise RuntimeError(f'端口 {args.port} 已被占用，请关闭占用程序或使用 --port 8001。') from exc
    prepare_environment()
    configure_key()
    process = subprocess.Popen([str(PYTHON), '-m', 'web', '--model', 'deepseek-flash', '--port', str(args.port)])
    try:
        deadline = time.monotonic() + 120
        while not service_ready(url):
            if process.poll() is not None:
                raise RuntimeError(f'服务启动失败（退出码 {process.returncode}），请查看上方日志。')
            if time.monotonic() >= deadline:
                raise RuntimeError('服务在 120 秒内未就绪，请检查上方日志。')
            time.sleep(0.25)
        open_page(url)
        print('请保留此终端；按 Ctrl+C 停止服务。', flush=True)
        process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n已停止。')
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f'启动失败：{error}', file=sys.stderr)
        sys.exit(1)
