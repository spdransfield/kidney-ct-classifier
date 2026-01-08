## Kidney CT image Classifier ##
### classifies kidney CT images into: normal, cyst, tumor, stone ###
### Samuel Dransfield ###

import os
from azure.cognitiveservices.vision.customvision.prediction import CustomVisionPredictionClient
from msrest.authentication import ApiKeyCredentials
from PIL import Image
from dotenv import load_dotenv


### get environment variables ##
load_dotenv(os.path.join(os.path.dirname(__file__), '..', 'config', '.env'))

class KidneyClassifier:



    ### initializer ###
    def __init__(self):

        ## get credentials ##
        self.prediction_key = os.getenv('PREDICTION_KEY')
        self.endpoint = os.getenv('PREDICTION_ENDPOINT')
        self.project_id = os.getenv('PROJECT_ID')
        self.publish_iteration_name = os.getenv('PUBLISHED_NAME')


        ## create client ##
        prediction_credentials = ApiKeyCredentials(in_headers={"Prediction-key": self.prediction_key})
        self.predictor = CustomVisionPredictionClient(self.endpoint, prediction_credentials)



    ## classify a  kidney CT image ##
    def classify_image(self, image_path):

        try:
            ### Open the image file ###
            with open(image_path, "rb") as image_contents:
                ### Send image to Azure and get prediction ###
                results = self.predictor.classify_image(
                    self.project_id,
                    self.publish_iteration_name,
                    image_contents.read()
                )

            ### parse results ###
            predictions = []
            for prediction in results.predictions:
                predictions.append({
                    'class': prediction.tag_name,
                    'confidence': round(prediction.probability * 100, 2)
                })

            ### sort by confidence ###
            predictions.sort(key=lambda x: x['confidence'], reverse=True)

            ### return ###
            return {
                'success': True,
                'top_prediction': predictions[0]['class'],
                'confidence': predictions[0]['confidence'],
                'all_predictions': predictions
            }

        except Exception as e:
            return {'success': False, 'error': str(e)}


def main():

    ## demo tester ##
    classifier = KidneyClassifier()
    print("=" * 50)
    print("Kidney CT Classifier - Ready!")
    print("=" * 50)


    ## image ##
    test_image = r"C:\Users\spdransf\Desktop\Normal- (777).jpg"
    print(f"\nClassifying: {test_image}")
    print("-" * 50)
    result = classifier.classify_image(test_image)

    ## reveal ##
    if result['success']:
        print(f"\n✓ PREDICTION: {result['top_prediction']}")
        print(f"✓ CONFIDENCE: {result['confidence']}%")
        print(f"\nAll predictions:")
        for pred in result['all_predictions']:
            print(f"  - {pred['class']}: {pred['confidence']}%")
    else:
        print(f"\n✗ ERROR: {result['error']}")



if __name__ == "__main__":
    main()