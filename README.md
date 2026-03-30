<h6 align="center">English</h6>

# Overview
This project is a **custom dataset** exercise for image recognition (animals). Instead of having a pre-made “template” dataset, I will learn how to **build the dataset myself** so my pipeline can work with the data I currently have.

The core idea is simple:
- The dataset reads images from a folder structure.
- It assigns **labels** based on the category folder name.
- It applies `transform` (resize + convert to tensor).
- It returns `(image_tensor, label_int)` for each sample.

This is an assignment during the *Deep Learning cơ bản* course by Vietnamese YouTuber **Việt Nguyễn AI**.

## Purpose
### Target (what this assignment focuses on)
- Learn how to **write a custom `Dataset`** class in PyTorch.
- Practice the common real-world step: **map folders/files -> (image, label)**.
- Practice data preprocessing via **`torchvision.transforms`**.
- Understand what your pipeline needs: `__len__` and `__getitem__`.

### Why this matters in real work
- In real-world work, datasets are rarely perfectly prepared like a textbook example.
- Category folder names might be different, the `train/test` split might be different, and the folder may even include files that are not images.
- So it's necessary to know how to **adapt your dataset loader** to match the dataset structure you receive.

## Key Insights
- A dataset loader is often the most important “glue code” in a ML project.
- Once `Dataset` is correct, the rest of training (model, loss, optimizer) becomes much easier.
- Debugging is visual: check an individual sample to verify that transforms and labels are correct.

## Dataset Format (Folder Structure)
This project expects the dataset folder to look like:

```text
data/
  animals/
    train/
      butterfly/
      cat/
      chicken/
      cow/
      dog/
      elephant/
      horse/
      sheep/
      spider/
      squirrel/
    test/
      butterfly/
      cat/
      ...
```

Each category folder contains image files. The dataset will scan all items inside the category folder.

## Conclusion
This project helps me learn how to **customize the dataset** when studying and working with deep learning. It trains me to think that real-world datasets are never perfect, so it's necessary to know how to adjust the loader to fit.


<br><br>

&nbsp;

<h6 align="center">Tiếng Việt</h6>

# Tổng quan
Đây là bài tập **custom dataset** cho bài toán nhận dạng ảnh động vật. Thay vì có một bộ dataset “chuẩn template” sẵn, tôi sẽ học cách tự xây dataset để pipeline học máy chạy được với **dữ liệu hiện đang có**.

Ý tưởng cốt lõi:
- Dataset sẽ đọc ảnh từ cấu trúc thư mục.
- Gán nhãn (label) dựa trên tên thư mục category.
- Áp dụng `transform` (resize + chuyển sang tensor).
- Trả về `(image_tensor, label_int)` cho từng mẫu.

Đây là bài tập trong khóa *Deep Learning cơ bản* của thầy **Việt Nguyễn AI**.

## Mục đích
### Mục tiêu (bài này tập trung vào)
- Học cách viết `Dataset` tùy biến trong PyTorch.
- Thực hành bước “thường gặp ngoài thực tế”: **chuyển dữ liệu theo folder -> (ảnh, nhãn)**.
- Dùng `torchvision.transforms` để tiền xử lý dữ liệu.
- Hiểu `Dataset` cần gì: `__len__` và `__getitem__`.

### Vì sao nó quan trọng khi đi làm
- Dataset ngoài đời hiếm khi “đẹp” như ví dụ trên lớp.
- Tên thư mục category có thể khác, cách chia train/test có thể khác, và trong folder có thể lẫn file không phải ảnh.
- Vì thế cần phải biết **tự chỉnh bộ nạp dataset** để khớp với cấu trúc dữ liệu nhận được.

## Những Hiểu biết Chính
- Dataset loader thường là phần “glue code” quan trọng nhất trong ML project.
- Khi dataset đúng, việc còn lại (model, loss, optimizer) sẽ dễ hơn rất nhiều.
- Debug bằng hình ảnh: kiểm tra một mẫu cụ thể để xác nhận transform và nhãn đúng.

## Dataset format (Cấu trúc thư mục)
Bộ dữ liệu mà project kỳ vọng có cấu trúc như:

```text
data/
  animals/
    train/
      butterfly/
      cat/
      chicken/
      cow/
      dog/
      elephant/
      horse/
      sheep/
      spider/
      squirrel/
    test/
      butterfly/
      cat/
      ...
```

Mỗi thư mục category chứa các file ảnh. Dataset sẽ quét tất cả các items trong thư mục category.

## Kết luận
Project này giúp tôi học cách **custom dataset** khi đi học và làm việc với deep learning. Tôi được luyện tư duy rằng: dataset ngoài đời không bao giờ hoàn hảo, nên cần biết chỉnh loader để phù hợp.
