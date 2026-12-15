#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>

using namespace cv;
using namespace std;

int main() {
    Mat image = imread("gazo1.jpg", IMREAD_COLOR);

    if (image.empty()) {
        cerr << "Goruntu okunamadi!" << endl;
        return 1;
    }

    Rect roiRect(
        image.cols / 4,
        image.rows / 4,
        image.cols / 2,
        image.rows / 2
    );

    Mat roi = image(roiRect);

    const int bins = 16;
    const float range[] = {0, 256};
    const float* ranges[] = {range};

    vector<float> featureVector;

    ofstream csv("feature_vectors.csv");
    csv << "Channel,Bin,NormalizedValue\n";

    const char* names[] = {"B", "G", "R"};

    for (int channel = 0; channel < 3; channel++) {
        Mat histogram;

        int channels[] = {channel};

        calcHist(
            &roi, 1, channels, Mat(),
            histogram, 1, &bins, ranges,
            true, false
        );

        histogram /= static_cast<float>(roi.total());

        for (int i = 0; i < bins; i++) {
            float value = histogram.at<float>(i);

            featureVector.push_back(value);

            csv << names[channel] << ","
                << i << ","
                << value << "\n";
        }
    }

    csv.close();

    cout << "ROI boyutu: "
         << roi.cols << " x " << roi.rows << endl;

    cout << "Oz nitelik vektoru uzunlugu: "
         << featureVector.size() << endl;

    cout << "Vektor degerleri:" << endl;

    for (size_t i = 0; i < featureVector.size(); i++) {
        cout << featureVector[i] << " ";
    }

    cout << endl;

    return 0;
}
