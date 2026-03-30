import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Resize, ToPILImage
import matplotlib.pyplot as plt

# Link dataset: https://www.kaggle.com/datasets/viratkothari/animal10

class AnimalDataset(Dataset):
    def __init__(self, root, train=True, transform=None):
        # 1) Chuẩn bị danh sách chứa đường dẫn ảnh và nhãn tương ứng.
        self.image_paths = []
        self.labels = []

        # 2) Danh sách các lớp (tên thư mục con) mà dataset sẽ đọc.
        #    Mỗi lớp sẽ được gán một số nhãn (index) theo thứ tự trong list này.
        self.categories = [
            "butterfly",
            "cat",
            "chicken",
            "cow",
            "dog",
            "elephant",
            "horse",
            "sheep",
            "spider",
            "squirrel",
        ]

        # 3) Lưu transform để lát nữa áp dụng lên ảnh khi lấy mẫu (__getitem__).
        self.transform = transform

        # 4) Xác định đường dẫn đến thư mục gốc của dataset.
        #    Ta sẽ có cấu trúc mong đợi: root/animals/train/<category>/... hoặc root/animals/test/<category>/...
        data_path = os.path.join(root, "animals")

        # 5) Chọn nhánh train hay test dựa theo biến train.
        if train:
            data_path = os.path.join(data_path, "train")
        else:
            data_path = os.path.join(data_path, "test")

        # 6) Duyệt từng category để xây "bảng" (index -> đường dẫn ảnh, nhãn).
        for i, category in enumerate(self.categories):
            # 6.1) Path tới thư mục của category hiện tại.
            data_files = os.path.join(data_path, category)

            # 6.2) Liệt kê tất cả file ảnh trong thư mục category đó.
            for item in os.listdir(data_files):
                # 6.3) Lấy đường dẫn đầy đủ tới ảnh.
                path = os.path.join(data_files, item)

                # 6.4) Lưu đường dẫn ảnh và nhãn (i) vào danh sách.
                self.image_paths.append(path)
                self.labels.append(i)

    def __len__(self):
        # 1) Dataset "có bao nhiêu mẫu" = số lượng nhãn (cũng bằng số lượng đường dẫn ảnh).
        return len(self.labels)

    def __getitem__(self, index):
        # 1) Dùng index để lấy đường dẫn ảnh tương ứng.
        image_path = self.image_paths[index]

        # 2) Mở ảnh và ép kiểu về RGB để đảm bảo luôn có 3 kênh màu.
        #    Bước này giúp transform phía sau không bị lỗi do ảnh grayscale/alpha.
        image = Image.open(image_path).convert("RGB")

        # 3) Lấy nhãn (label) ứng với ảnh đó.
        label = self.labels[index]

        # 4) Nếu có transform thì áp dụng lên ảnh để đưa về đúng format cho mô hình.
        if self.transform:
            image = self.transform(image)

        # 5) Trả về cặp (ảnh đã xử lý, nhãn).
        #    Lát nữa DataLoader (nếu dùng) sẽ dùng format này để tạo batch.
        return image, label


if __name__ == "__main__":
    # 1) Lấy đường dẫn thư mục chứa file này (main.py).
    _script_dir = os.path.dirname(os.path.abspath(__file__))

    # 2) Từ thư mục script, trỏ tới thư mục data mà bạn đặt dataset.
    #    Ví dụ mong đợi: ./data/animals/train/<category>/...
    data_root = os.path.join(_script_dir, "data")

    # 3) Định nghĩa transform: resize về kích thước cố định và chuyển sang tensor.
    #    - Resize((224,224)): biến mọi ảnh về cùng kích thước.
    #    - ToTensor(): chuyển PIL image -> torch.Tensor và chuẩn hóa theo kiểu torchvision.
    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
    ])

    # 4) Khởi tạo dataset cho nhánh train.
    #    Lúc này dataset sẽ "quét" thư mục và xây danh sách image_paths + labels.
    dataset = AnimalDataset(root=data_root, train=True, transform=transform)

    # 5) Chọn một index để thử lấy đúng 1 mẫu.
    #    Lưu ý: index phải nằm trong [0, len(dataset)-1].
    index = 2555

    # 6) Lấy ảnh + label tại index đã chọn.
    #    (Tương đương với dataset[index], nhưng ở đây bạn đang gọi trực tiếp __getitem__.)
    image, label = dataset.__getitem__(index)

    # 7) In ra shape của tensor ảnh để kiểm tra transform có chạy đúng không.
    #    Thường sẽ là: (3, 224, 224).
    print(image.shape)

    # 8) In ra nhãn để kiểm tra bạn lấy đúng category chưa.
    print(label)

    # 9) Vẽ ảnh để trực quan kiểm tra mẫu dữ liệu.
    #    Vì image đang là Tensor nên phải đổi lại về PIL trước khi dùng plt.imshow.
    plt.imshow(ToPILImage()(image))
    plt.show()
