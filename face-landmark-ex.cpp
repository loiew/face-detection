//https://docs.opencv.org/4.13.0/d2/d42/tutorial_face_landmark_detection_in_an_image.html

// Command to be typed for running the sample
//./sampleDetectLandmarks -file=trained_model.dat -face_cascade=lbpcascadefrontalface.xml -image=/path_to_image/image.jpg
//./face-landmark-ex.cpp -file=trained_model.dat -face_cascade=lbpcascadefrontalface.xml -image=/IMG_6646.jpeg

using namespace std;
#include <opencv2/opencv.hpp>
#include <iostream>

CascadeClassifier face_cascade;
face_cascade.load(cascade_name);

Mat img = imread(image);
Ptr<Facemark> facemark = createFacemarkKazemi();
facemark->loadModel(filename);
cout<<"Loaded model"<<endl;

vector<Rect> faces;
resize(img,img,Size(460,460),0,0,INTER_LINEAR_EXACT);
 
Mat gray;
vector<Rect> faces;
if(img.channels()>1){
    cvtColor(img.getMat(),gray,COLOR_BGR2GRAY);
}
else{
    gray = img.getMat().clone();
}
equalizeHist( gray, gray );
 
face_cascade.detectMultiScale( gray, faces, 1.1, 3,0, Size(30, 30) );

vector< vector<Point2f> > shapes;
 
if (facemark->fit(img,faces,shapes))
{
    for ( size_t i = 0; i < faces.size(); i++ )
    {
        cv::rectangle(img,faces[i],Scalar( 255, 0, 0 ));
    }
    for (unsigned long i=0;i<faces.size();i++){
        for(unsigned long k=0;k<shapes[i].size();k++)
            cv::circle(img,shapes[i][k],5,cv::Scalar(0,0,255),FILLED);
    }
    namedWindow("Detected_shape");
    imshow("Detected_shape",img);
    waitKey(0);
}