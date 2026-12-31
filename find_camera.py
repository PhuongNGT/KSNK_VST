import subprocess
import re

def find_cameras_in_subnet(subnet):
    """Tìm các camera trong subnet"""
    print(f"Scanning {subnet} for cameras...")
    
    # Sử dụng nmap hoặc ping scan
    result = subprocess.run(
        ['nmap', '-p', '554', '--open', '-oG', '-', subnet],
        capture_output=True,
        text=True
    )
    
    cameras = []
    for line in result.stdout.split('\n'):
        if '554/open' in line:
            ip_match = re.search(r'(\d+\.\d+\.\d+\.\d+)', line)
            if ip_match:
                ip = ip_match.group(1)
                cameras.append(ip)
    
    return cameras

# Thử các subnet phổ biến
subnets = ['192.0.2.2/24', '192.0.2.17/24', '192.0.2.1/24']

for subnet in subnets:
    cameras = find_cameras_in_subnet(subnet)
    if cameras:
        print(f"\nCameras found in {subnet}:")
        for ip in cameras:
            # Test các URL pattern phổ biến
            patterns = [
                f"rtsp://admin:@{ip}:554/Streaming/Channels/101",
                f"rtsp://admin:@{ip}:554/cam/realmonitor?channel=1&subtype=0",
                f"rtsp://admin:@{ip}:554/user=admin_password=_channel=1_stream=0.sdp",
                f"rtsp://admin:@{ip}:554/h264/ch1/main/av_stream"
            ]
            print(f"  {ip}: {patterns[0]}")
