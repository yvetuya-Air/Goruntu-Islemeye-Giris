
#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
// Lecture avec une valeur nulle en dehors de l'image
double pixel(const cv::Mat& image, int y, int x) {
    if (y < 0 || y >= image.rows || x < 0 || x >= image.cols)
        return 0.0;

    return image.at<unsigned char>(y, x);
}

// Interpolation entre les quatre pixels voisins
double interpolate(const cv::Mat& image, double y, double x) {
    int y0 = static_cast<int>(std::floor(y));
    int x0 = static_cast<int>(std::floor(x));

    double dy = y - y0;
    double dx = x - x0;

    return
        (1-dy)*(1-dx)*pixel(image, y0,   x0) +
        (1-dy)*dx    *pixel(image, y0,   x0+1) +
        dy*(1-dx)   *pixel(image, y0+1, x0) +
        dy*dx       *pixel(image, y0+1, x0+1);
}

cv::Mat colorDescriptor(const cv::Mat& image) {
    const int bins = 16;
    const float range[] = {0.0f, 256.0f};
    const float* ranges[] = {range};

    // Une ligne, 48 colonnes, nombres flottants 32 bits
    cv::Mat colorFeatures = cv::Mat::zeros(1, 48, CV_32F);

    const char* names[] = {"B", "G", "R"};

    for (int channel = 0; channel < 3; ++channel) {
        cv::Mat histogram;
        int channels[] = {channel};

        cv::calcHist(
            &image, 1, channels, cv::Mat(),
            histogram, 1, &bins, ranges
        );

        // Normalisation L1 : somme des 16 valeurs = 1
        cv::normalize(
            histogram, histogram,
            1.0, 0.0, cv::NORM_L1
        );

        for (int bin = 0; bin < bins; ++bin) {
            colorFeatures.at<float>(0, channel * bins + bin)
                = histogram.at<float>(bin);
        }


    }

    return colorFeatures;
}
cv::Mat lbpDescriptor(const cv::Mat& gray) {
    cv::Mat lbpImage(gray.size(), CV_8U);
    cv::Mat features = cv::Mat::zeros(1, 256, CV_32F);

    const double pi = std::acos(-1.0);

    for (int y = 0; y < gray.rows; ++y) {
        for (int x = 0; x < gray.cols; ++x) {
            double center = gray.at<unsigned char>(y, x);
            unsigned int code = 0;

            for (int p = 0; p < 8; ++p) {
                double angle = 2.0 * pi * p / 8.0;

                // Cercle de rayon 1 : départ à droite
                double dx = std::round(std::cos(angle) * 1e5) / 1e5;
                double dy = std::round(-std::sin(angle) * 1e5) / 1e5;

                double neighbor = interpolate(gray, y + dy, x + dx);

                if (neighbor >= center ||
                    std::abs(neighbor - center) < 1e-7) {
                    code |= (1u << p);
                }
            }

            lbpImage.at<unsigned char>(y, x) =
                static_cast<unsigned char>(code);

            features.at<float>(0, code) += 1.0f;
        }
    }

    // Normalisation L1 : somme du vecteur = 1
    cv::normalize(features, features, 1.0, 0.0, cv::NORM_L1);

    return features;
}
cv::Mat hogDescriptor(const cv::Mat& gray) {
    cv::HOGDescriptor hog(
        cv::Size(128, 128),
        cv::Size(16, 16),
        cv::Size(8, 8),
        cv::Size(8, 8),
        9
    );

    std::vector<float> descriptors;
    hog.compute(gray, descriptors);

    if (descriptors.empty()) {
        std::cerr << "Le vecteur HOG est vide.\n";
        throw std::runtime_error("Vecteur HOG vide");
    }

    // Une ligne contenant toutes les caracteristiques HOG
    cv::Mat hogFeatures = cv::Mat(descriptors).reshape(1, 1).clone();

    // Normalisation L2 globale, apres celle des blocs HOG
    cv::normalize(
        hogFeatures, hogFeatures,
        1.0, 0.0, cv::NORM_L2
    );

    return hogFeatures;
}

cv::Mat extractFeatures(const std::string& path) {
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Image illisible : " + path);
    cv::resize(image, image, cv::Size(128,128), 0,0,cv::INTER_LINEAR);
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Mat> blocks = {
        colorDescriptor(image), lbpDescriptor(gray), hogDescriptor(gray)
    };
    // Une norme L2 unitaire par famille : meme poids initial.
    // Les vecteurs nuls restent nuls. Aucune statistique apprise du test.
    for (auto& block : blocks)
        cv::normalize(block,block,1.0,0.0,cv::NORM_L2);
    cv::Mat row;
    cv::hconcat(blocks,row);
    if (row.rows != 1 || row.cols != 8404 || row.type() != CV_32F
        || !cv::checkRange(row))
        throw std::runtime_error("Vecteur invalide : " + path);
    return row;
}

void process(const std::string& manifest, const std::string& output) {
    std::ifstream input(manifest);
    if (!input) throw std::runtime_error("Manifeste introuvable : " + manifest);
    cv::Mat X, y(0,1,CV_32S);
    std::vector<std::string> paths;
    std::string line;
    while (std::getline(input,line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) throw std::runtime_error("Ligne invalide");
        int label = std::stoi(line.substr(0,tab));
        std::string path = line.substr(tab+1);
        if (label < 0 || label > 4) throw std::runtime_error("Etiquette invalide");
        X.push_back(extractFeatures(path));
        y.push_back(label);
        paths.push_back(path);
    }
    if (X.empty() || y.type() != CV_32S || y.cols != 1 || y.rows != X.rows)
        throw std::runtime_error("Matrices invalides");
    cv::FileStorage fs(output,cv::FileStorage::WRITE);
    if (!fs.isOpened()) throw std::runtime_error("Ecriture impossible : " + output);
    fs << "X" << X << "y" << y << "paths" << paths;
    fs << "class_names" << std::vector<std::string>{
        "airplanes","Motorbikes","watch","bonsai","butterfly"};
    fs << "color_size" << 48 << "lbp_size" << 256 << "hog_size" << 8100;
    fs << "normalization" << "L2 per descriptor family; no final L2";
    fs << "seed" << 42;
    fs.release();
    // Verification de la sauvegarde et des types apres relecture.
    cv::FileStorage saved(output,cv::FileStorage::READ);
    cv::Mat xr,yr;
    saved["X"] >> xr; saved["y"] >> yr;
    if (xr.type()!=CV_32F || yr.type()!=CV_32S || xr.size()!=X.size()
        || yr.size()!=y.size() || cv::norm(X,xr,cv::NORM_INF)>1e-6
        || cv::norm(y,yr,cv::NORM_INF)!=0)
        throw std::runtime_error("Verification du fichier echouee");
    std::cout << output << "\nX : " << X.rows << " x " << X.cols
              << " (CV_32F)\ny : " << y.rows << " x " << y.cols
              << " (CV_32S)\nSauvegarde et relecture verifiees.\n\n";
}
int main(int argc,char** argv) {
    try {
        if(argc!=5) throw std::runtime_error("Indiquer deux manifestes et deux sorties");
        process(argv[1],argv[2]);
        process(argv[3],argv[4]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
