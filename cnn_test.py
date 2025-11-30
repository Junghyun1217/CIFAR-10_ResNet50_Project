import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
from tqdm import tqdm

class Cutout(object):
    """
    Randomly mask out one or more square regions from an image.
    (이미지에서 하나 이상의 정사각형 영역을 무작위로 마스킹합니다.)
    """
    def __init__(self, n_holes, length):
        self.n_holes = n_holes # 가릴 영역의 수
        self.length = length   # 가릴 영역의 한 변 길이 (예: 16x16)

    def __call__(self, img):
        h = img.size(1)
        w = img.size(2)

        mask = torch.ones((h, w), dtype=torch.float32)

        for _ in range(self.n_holes):
            # 🌟 수정 1: 좌표를 텐서로 유지합니다. (item() 제거)
            # torch.randint의 결과는 size=(1,) 텐서로 남습니다.
            y = torch.randint(h, size=(1,))
            x = torch.randint(w, size=(1,))
            
            # 🌟 수정 2: y1, y2, x1, x2 계산 시 torch.clamp에 텐서 전달
            # clamp의 첫 번째 인수가 텐서이므로 오류가 발생하지 않습니다.
            y1 = torch.clamp(y - self.length // 2, 0, h).item()
            y2 = torch.clamp(y + self.length // 2, 0, h).item()
            x1 = torch.clamp(x - self.length // 2, 0, w).item()
            x2 = torch.clamp(x + self.length // 2, 0, w).item()

            # 마스크 영역을 0으로 채움 (가리기)
            # 인덱싱에는 파이썬 정수가 필요하므로, 여기서는 .item()으로 변환된 결과를 사용합니다.
            mask[y1:y2, x1:x2] = 0.

        # 마스크를 이미지에 적용
        mask = mask.expand_as(img)
        img = img * mask

        return img

if __name__ == '__main__':
    
    # ===============================================
    # A. 데이터 로드 및 전처리 (1회만 실행됨)
    # ===============================================

    # 1. GPU 장치 설정 (RTX 4070 사용)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'사용 장치: {device}')

    # 2. 데이터 전처리
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), # 이미지를 무작위로 자르기
        transforms.RandomHorizontalFlip(),    # 좌우 반전
        transforms.ToTensor(), 
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        Cutout(n_holes=1, length=16)  # 🌟 Cutout 적용 (16x16 크기 영역 하나를 가림)
    ])

    # 테스트 데이터에는 증강 없이 정규화만 적용 (공정한 평가)
    test_transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # 3. CIFAR-10 데이터셋 다운로드 및 로드 (download=True로 자동 다운로드)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)

    # 4. 데이터 로더 (미니배치 설정)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1024, shuffle=True, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=4)


    # ===============================================
    # B. CNN 모델 정의 및 GPU 이동
    # ===============================================
    import torchvision.models as models
    # nn, torch는 이미 import 되어 있지만, models를 사용하기 위해 torchvision.models를 import 합니다.
    # (파일 맨 위쪽의 import 목록에 추가하는 것이 가장 좋지만, 여기에 추가해도 동작합니다.)

    # 1. ImageNet으로 사전 학습된 ResNet-18 모델을 로드합니다.
    # weights='IMAGENET1K_V1'이 ImageNet으로 학습된 가중치를 불러오는 명령입니다.
    model = models.resnet50(weights='IMAGENET1K_V2')

    # 2. ResNet의 마지막 완전 연결 계층(Fully Connected Layer)을 수정합니다.
    # CIFAR-10은 10개 클래스이므로, 최종 출력층의 뉴런 수를 10개로 교체합니다.
    num_ftrs = model.fc.in_features  # ResNet 마지막 계층의 입력 뉴런 수를 가져옴
    model.fc = nn.Linear(num_ftrs, 10) # 출력 뉴런 수를 10개(CIFAR-10 클래스 수)로 교체

    # 3. 모델을 GPU로 이동
    model = model.to(device)


    # ===============================================
    # C. 모델 학습 및 출력
    # ===============================================

    criterion = nn.CrossEntropyLoss()
    # 🌟 최적화 도구를 SGD로 변경, Momentum 0.9, Learning Rate 0.01로 시작
    optimizer = optim.SGD(model.parameters(), lr=0.005, momentum=0.9)
    # optimizer = optim.Adam(model.parameters(), lr=0.001) 아담 옵티마이저
    # 모델 학습
    num_epochs = 200
    total_step = len(train_loader)
    # 🌟 학습률 스케줄러 추가 (Cosine Annealing)
    # 100 Epoch 동안 학습률을 0.01에서 점진적으로 0까지 감소시킵니다.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.0001)
    best_accuracy = 0.0
    current_loss = 0 # Epoch의 누적 Loss를 저장할 변수

    print("\n----- 모델 학습 시작 (ResNet-50 + Cutout + Best Accuracy 추적) -----")

    for epoch in range(num_epochs):
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False)
        
        # for i, (images, labels) in enumerate(train_loader): <-- 이 줄 대신
        for i, (images, labels) in enumerate(train_bar): # 🌟 2. tqdm 객체(train_bar)를 순회합니다.
            images = images.to(device)
            labels = labels.to(device)

            # 순전파 -> 역전파 -> 최적화
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad() 
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            # 🌟 3. 진행률 바에 실시간 Loss 값을 표시합니다. (set_postfix)
            train_bar.set_postfix({'Loss': f'{loss.item():.4f}'})

        # ------------------ 2. 평가 (Evaluation) ------------------
        model.eval() # 모델을 평가 모드로 전환
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # Epoch Accuracy 계산
        epoch_accuracy = 100 * correct / total

        # ------------------ 3. 스케줄러 업데이트 및 결과 출력 ------------------
        scheduler.step()

        avg_epoch_loss = running_loss / total_step 
        current_lr = optimizer.param_groups[0]['lr']

        # 🌟 Best Accuracy 갱신 및 모델 저장 (Checkpointing)
        if epoch_accuracy > best_accuracy:
            best_accuracy = epoch_accuracy
            # 🌟 가장 좋은 성능을 냈던 모델의 가중치를 저장합니다.
            torch.save(model.state_dict(), 'best_cifar10_resnet50.pth') 

        # 🌟 Epoch당 Loss와 Accuracy를 함께 출력합니다.
        print(
            f'Epoch [{epoch+1}/{num_epochs}] 완료. '
            f'Train Loss: {avg_epoch_loss:.4f}, '
            f'Test Acc: {epoch_accuracy:.2f} %, '
            f'Best Acc: {best_accuracy:.2f} %, ' # 🌟 최고 정확도 추적 출력
            f'LR: {current_lr:.6f}'
        )

    print("----- 모델 학습 완료 -----")
    print(f'\n[최종 결과] 200 Epoch 동안 달성한 최고 정확도 (Best Test Accuracy): {best_accuracy:.2f} %')

   