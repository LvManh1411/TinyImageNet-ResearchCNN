"""Hàm dùng chung. Đọc notebook trước; không cần chạy trực tiếp file này."""
from pathlib import Path
import json, random, time, hashlib, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

VERSION = 'colab_v1'

def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def prepare_data(zip_path, destination=Path('/content/tiny_data')):
    """Chép ZIP một lần sang ổ tạm; giải nén và tìm thư mục dữ liệu chuẩn."""
    zip_path, destination = Path(zip_path), Path(destination)
    if not zip_path.is_file():
        raise FileNotFoundError(f'Chưa thấy ZIP: {zip_path}. Kiểm tra tên và upload Drive đã xong.')
    signature = [str(zip_path), zip_path.stat().st_size, zip_path.stat().st_mtime]
    marker = destination / '_ready.json'
    if marker.exists():
        info = json.loads(marker.read_text())
        if info['zip'] != signature:
            raise ValueError('ZIP đã thay đổi. Đổi destination sang thư mục ổ tạm mới.')
        return Path(info['root'])
    destination.mkdir(parents=True, exist_ok=True)
    local_zip = destination / '_dataset.zip'
    print('Đang chép ZIP từ Drive sang Colab...')
    shutil.copy2(zip_path, local_zip)
    with zipfile.ZipFile(local_zip) as z:
        total = sum(f.file_size for f in z.infolist())
        if shutil.disk_usage(destination).free < total + 1024**3:
            raise RuntimeError('Ổ tạm không đủ dung lượng giải nén ZIP.')
        for f in z.infolist():
            if not (destination / f.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError('ZIP có đường dẫn không hợp lệ.')
        for f in tqdm(z.infolist(), desc='Giải nén'):
            z.extract(f, destination)
    roots = [p.parent for p in destination.rglob('wnids.txt')
             if (p.parent / 'train').is_dir() and (p.parent / 'val/val_annotations.txt').is_file()]
    if len(roots) != 1:
        raise ValueError('ZIP phải chứa đúng một Tiny ImageNet chuẩn: wnids.txt, train/, val/val_annotations.txt.')
    root = roots[0]
    save_json({'zip': signature, 'root': str(root)}, marker)
    local_zip.unlink()
    return root


def make_split(root, output):
    """Mỗi lớp: 450 ảnh train + 50 validation nội bộ. Đường dẫn tương đối."""
    root, output = Path(root), Path(output)
    classes = sorted(root.joinpath('wnids.txt').read_text().split())
    if len(classes) != 200 or len(set(classes)) != 200:
        raise ValueError('Cần đúng 200 mã lớp trong wnids.txt.')
    mapping = {name: i for i, name in enumerate(classes)}
    split = {'version': VERSION, 'seed': 42, 'classes': classes,
             'train': [], 'internal_val': [], 'official_val': []}
    rng = random.Random(42)
    for name in classes:
        images = sorted((root / 'train' / name / 'images').glob('*.JPEG'))
        if len(images) != 500:
            raise ValueError(f'{name}: có {len(images)} ảnh JPEG, cần 500.')
        rng.shuffle(images)
        for key, paths in [('internal_val', images[:50]), ('train', images[50:])]:
            split[key].extend([[str(p.relative_to(root)), mapping[name]] for p in paths])
    for line in (root / 'val/val_annotations.txt').read_text().splitlines():
        fields = line.split()
        p = root / 'val/images' / fields[0]
        if not p.is_file():
            raise FileNotFoundError(p)
        split['official_val'].append([str(p.relative_to(root)), mapping[fields[1]]])
    if len(split['official_val']) != 10000:
        raise ValueError('Cần đúng 10.000 ảnh validation chính thức.')
    for key in ['train', 'internal_val', 'official_val']:
        paths = [r[0] for r in split[key]]
        assert len(paths) == len(set(paths)), f'Trùng ảnh trong {key}'
    assert not (set(x[0] for x in split['train']) & set(x[0] for x in split['internal_val']))
    if output.exists():
        if json.loads(output.read_text()) != split:
            raise ValueError('Split cũ khác dữ liệu hiện tại. Dùng thư mục dự án mới.')
    else:
        save_json(split, output)
    print({key: len(split[key]) for key in ['train', 'internal_val', 'official_val']})
    return split


class ImageDataset(Dataset):
    def __init__(self, root, rows, augmentation=False):
        self.root, self.rows = Path(root), rows
        steps = [transforms.Resize((64, 64))]
        if augmentation:
            steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
        steps += [transforms.ToTensor(), transforms.Normalize((.480, .448, .398), (.230, .226, .226))]
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, label = self.rows[index]
        with Image.open(self.root / name) as im:
            image = self.transform(im.convert('RGB'))
        return image, label


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(root, rows, batch_size=32, augmentation=False, shuffle=False, seed=42, workers=2):
    return DataLoader(ImageDataset(root, rows, augmentation), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))


class Block(nn.Module):
    """Hai convolution. Cùng tham số; residual chỉ bật/tắt phép cộng x."""
    def __init__(self, channels, residual):
        super().__init__()
        self.residual = residual
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        y = self.layers(x)
        return torch.relu(y + x if self.residual else y)


class ResearchCNN(nn.Module):
    """Nông: 1 block/stage (9 conv); sâu: 2 block/stage (15 conv)."""
    def __init__(self, depth='shallow', residual=False, base_channels=24, num_classes=200):
        super().__init__()
        if depth not in ['shallow', 'deep']:
            raise ValueError(depth)
        layers, previous = [], 3
        for channels in [base_channels, base_channels * 2, base_channels * 4]:
            layers += [nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.ReLU(), nn.MaxPool2d(2)]
            layers += [Block(channels, residual) for _ in range(1 if depth == 'shallow' else 2)]
            previous = channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(previous, num_classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


Q1 = [dict(name='Q1_Shallow_Plain', depth='shallow', residual=False, augmentation=False, weight_decay=0.),
      dict(name='Q1_Shallow_Residual', depth='shallow', residual=True, augmentation=False, weight_decay=0.),
      dict(name='Q1_Deep_Plain', depth='deep', residual=False, augmentation=False, weight_decay=0.),
      dict(name='Q1_Deep_Residual', depth='deep', residual=True, augmentation=False, weight_decay=0.)]
Q2 = [dict(name=name, depth='deep', residual=True, augmentation=aug, weight_decay=wd)
      for name, aug, wd in [('Q2_R0_None', False, 0.), ('Q2_R1_Aug', True, 0.),
                            ('Q2_R2_WD5e4', False, .0005), ('Q2_R3_Aug_WD5e4', True, .0005)]]
DEFAULT = dict(epochs=15, batch_size=32, learning_rate=.001, base_channels=24, seed=42, workers=2)


def build_model(config):
    return ResearchCNN(config['depth'], config['residual'], config['base_channels'])


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    loss_sum, correct, count = 0., 0, 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction='sum').item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return loss_sum / count, correct / count


def save_checkpoint(state, path):
    tmp = Path(str(path) + '.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def run_experiment(project, root, split, experiment, settings=None, require_gpu=True):
    config = {**DEFAULT, **(settings or {}), **experiment, 'version': VERSION}
    config['split_hash'] = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if require_gpu and device.type != 'cuda':
        raise RuntimeError('Chưa có GPU. Vào Runtime > Change runtime type > GPU.')
    folder = Path(project) / 'runs' / config['name']
    folder.mkdir(parents=True, exist_ok=True)
    set_seed(config['seed'])  # Phải đặt trước khi khởi tạo model.
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    history, best, start = [], -1., 1
    last = folder / 'last.pt'
    if last.exists():
        # Chỉ load checkpoint do chính bộ code này tạo, không dùng file không rõ nguồn.
        state = torch.load(last, map_location=device, weights_only=False)
        # Cho phép tăng tổng epoch; giữ nguyên các thông số khác.
        saved_config = dict(state['config'])
        current_config = dict(config)

        old_epochs = saved_config.pop('epochs')
        new_epochs = current_config.pop('epochs')

        if saved_config != current_config:
            raise ValueError('Các thông số ngoài epochs không khớp checkpoint.')

        if new_epochs < old_epochs or new_epochs < state['epoch']:
            raise ValueError('Không được giảm tổng epoch khi tiếp tục.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, best, start = state['history'], state['best'], state['epoch'] + 1
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print(f"Tiếp tục {config['name']} từ epoch {start}")
    save_json(config, folder / 'config.json')
    save_json({'torch': torch.__version__, 'device': str(device),
               'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}, folder / 'environment.json')
    val_loader = loader(root, split['internal_val'], config['batch_size'], workers=config['workers'])
    # Đánh giá train trên ảnh không augmentation, cùng mode eval như validation.
    clean_train_loader = loader(root, split['train'], config['batch_size'], workers=config['workers'])
    for epoch in range(start, config['epochs'] + 1):
        begin = time.time()
        # Seed riêng cho từng epoch: chạy lại epoch có thứ tự dữ liệu xác định.
        set_seed(config['seed'] + epoch)
        train_loader = loader(root, split['train'], config['batch_size'], config['augmentation'], True,
                              config['seed'] + epoch, config['workers'])
        model.train()
        total_loss, correct, count = 0., 0, 0
        for x, y in tqdm(train_loader, desc=f"{config['name']} | epoch {epoch}/{config['epochs']}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
        train_loss, train_acc = evaluate(model, clean_train_loader, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        row = dict(epoch=epoch, online_train_loss=total_loss/count, online_train_accuracy=correct/count,
                   train_loss=train_loss, train_accuracy=train_acc, val_loss=val_loss, val_accuracy=val_acc,
                   gap=train_acc-val_acc, seconds=time.time()-begin)
        history.append(row)
        improved = val_acc > best
        best = max(best, val_acc)
        state = dict(config=config, epoch=epoch, history=history, best=best,
                     model=model.state_dict(), optimizer=optimizer.state_dict())
        if improved:
            save_checkpoint(state, folder / 'best.pt')
        save_checkpoint(state, last)
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print(f"ĐÃ LƯU epoch {epoch} | train={train_acc:.4f} | val={val_acc:.4f} | gap={train_acc-val_acc:.4f}")
    return pd.DataFrame(history)


def summarize(project, experiments):
    import matplotlib.pyplot as plt
    project = Path(project)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for exp in experiments:
        folder = project / 'runs' / exp['name']
        if not (folder / 'last.pt').exists():
            print('Chưa chạy:', exp['name'])
            continue
        state = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        h = pd.DataFrame(state['history'])
        config = state['config']
        best_row = h.loc[h.val_accuracy.idxmax()]
        rows.append({**exp, 'completed_epochs': len(h), 'target_epochs': config['epochs'],
                     'complete': len(h) >= config['epochs'], 'best_epoch': int(best_row.epoch),
                     'train_accuracy': best_row.train_accuracy, 'val_accuracy': best_row.val_accuracy,
                     'val_loss': best_row.val_loss, 'gap': best_row.gap,
                     'parameters': sum(p.numel() for p in build_model(config).parameters())})
        for ax, metric in zip(axes, ['val_accuracy', 'val_loss', 'gap']):
            ax.plot(h.epoch, h[metric], label=exp['name'])
            ax.set(xlabel='Epoch', ylabel=metric)
            ax.grid(alpha=.3)
    prefix = experiments[0]['name'].split('_')[0].lower()
    out = project / 'results'
    out.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f'{prefix}_summary.csv', index=False)
    if rows:
        axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f'{prefix}_curves.png', dpi=160)
    plt.show()
    return frame


def factorial_effects(summary, kind):
    """Dùng accuracy tại epoch tốt nhất; đơn vị điểm phần trăm, chưa là kiểm định thống kê."""
    if len(summary) != 4 or not summary.complete.all():
        print('Chưa đủ 4 thí nghiệm hoàn tất; chưa tính hiệu ứng.')
        return None
    def value(a, b):
        mask = ((summary.depth == ('deep' if a else 'shallow')) & (summary.residual == b)) if kind == 'Q1' else ((summary.augmentation == a) & ((summary.weight_decay > 0) == b))
        return float(summary.loc[mask, 'val_accuracy'].iloc[0]) * 100
    y00, y01, y10, y11 = [value(a, b) for a, b in [(False,False),(False,True),(True,False),(True,True)]]
    return {'factor_A': 'depth' if kind == 'Q1' else 'augmentation',
            'factor_B': 'residual' if kind == 'Q1' else 'weight_decay',
            'effect_A_pp': ((y10-y00)+(y11-y01))/2,
            'effect_B_pp': ((y01-y00)+(y11-y10))/2,
            'interaction_pp': y11-y10-y01+y00}


def final_evaluation(project, root, split):
    """Chọn bằng internal validation; official validation chỉ đánh giá mô hình đã chọn."""
    from sklearn.metrics import f1_score, confusion_matrix
    project = Path(project)
    output = project / 'results/official_validation_final.csv'
    if output.exists():
        print('Đã có đánh giá cuối; đọc kết quả đã lưu.')
        return pd.read_csv(output)
    candidates = []
    common = None
    expected_hash = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    for exp in Q1 + Q2:
        folder = project / 'runs' / exp['name']
        if not (folder / 'last.pt').exists():
            raise ValueError(f"Chưa chạy {exp['name']}")
        last = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
        if last['epoch'] != last['config']['epochs']:
            raise ValueError(f"Chưa đủ epoch: {exp['name']}")
        cfg = last['config']
        if cfg['split_hash'] != expected_hash or any(cfg[k] != v for k, v in exp.items()):
            raise ValueError('Checkpoint không khớp dữ liệu hoặc thiết kế thí nghiệm hiện tại.')
        signature = {k: cfg[k] for k in ['epochs', 'batch_size', 'learning_rate', 'base_channels', 'seed', 'version']}
        if common is not None and common != signature:
            raise ValueError('Các thí nghiệm không cùng cấu hình đối chứng.')
        common = signature
        candidates.append((last['best'], exp['name']))
    # Nếu bằng điểm, chọn tên theo thứ tự chữ cái để quy tắc xác định.
    selected = sorted(candidates, key=lambda x: (-x[0], x[1]))[0][1]
    state = torch.load(project / 'runs' / selected / 'best.pt', map_location='cpu', weights_only=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(state['config']).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    labels, predictions, top5_correct, total_loss = [], [], 0, 0.
    batches = loader(root, split['official_val'], state['config']['batch_size'], workers=state['config']['workers'])
    with torch.no_grad():
        for x, y in tqdm(batches, desc='Official validation'):
            logits = model(x.to(device))
            top5_correct += (logits.topk(5, dim=1).indices.cpu() == y[:, None]).any(1).sum().item()
            total_loss += nn.functional.cross_entropy(logits, y.to(device), reduction='sum').item()
            labels.extend(y.tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    result = pd.DataFrame([dict(experiment=selected, best_epoch=state['epoch'],
        top1_accuracy=float(np.mean(np.array(labels)==np.array(predictions))),
        top5_accuracy=top5_correct/len(labels), macro_f1=f1_score(labels, predictions, labels=list(range(200)), average='macro', zero_division=0),
        loss=total_loss/len(labels), images=len(labels))])
    out = project / 'results'
    save_checkpoint({'config': state['config'], 'model': state['model'], 'classes': split['classes']}, out / 'selected_model.pt')
    pd.DataFrame({'image': [r[0] for r in split['official_val']], 'label': labels, 'prediction': predictions}).to_csv(out/'official_predictions.csv', index=False)
    pd.DataFrame(confusion_matrix(labels, predictions, labels=list(range(200))), index=split['classes'], columns=split['classes']).to_csv(out/'confusion_matrix.csv')
    result.to_csv(output, index=False)
    return result
