#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    Mat image = imread("gazo1.jpg", IMREAD_COLOR);

    if (image.empty()) {
        cerr << "Goruntu okunamadi!" << endl;
        return 1;
    }

    int x = image.cols / 4;
    int y = image.rows / 4;
    int width = image.cols / 2;
    int height = image.rows / 2;

    Rect roiRect(x, y, width, height);

    Mat roi = image(roiRect).clone();
    Mat marked = image.clone();

    rectangle(marked, roiRect, Scalar(0, 0, 255), 3);

    imwrite("roi_selected.png", marked);
    imwrite("roi_cropped.png", roi);

    cout << "Goruntu boyutu: "
         << image.cols << " x " << image.rows << endl;

    cout << "ROI konumu: (" << x << ", " << y << ")" << endl;

    cout << "ROI boyutu: "
         << width << " x " << height << endl;

    cout << "ROI piksel sayisi: "
         << roi.total() << endl;

    return 0;
}
