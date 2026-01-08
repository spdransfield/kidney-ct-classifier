## Test the kidney classifier on unseen images ##
## Tests on images 100 images NOT used in training ##
## Samuel Dransfield ##

import os
from classifier import KidneyClassifier


## Test model on unseen images ##
def test_accuracy(ct_set_path, images_per_class=100, start_index=500):
    ## Init ##
    classifier = KidneyClassifier()

    ## 4 classes ##
    classes = ['Normal', 'Cyst', 'Tumor', 'Stone']

    ## Track results  ##
    results = {}
    for cls in classes:
        results[cls] = {'correct': 0, 'total': 0}

    ## prints ##
    print("=" * 70)
    print("KIDNEY CT CLASSIFIER - ACCURACY TEST")
    print("=" * 70)
    print(f"Testing {images_per_class} images per class")
    print(f"Using images starting from index {start_index}")
    print("=" * 70)

    #### main test loop ####

    # Test each class #
    for class_name in classes:

        class_folder = os.path.join(ct_set_path, class_name)


        print(f"\nTesting {class_name}...")
        print("-" * 70)


        # get all image files in this class folder #
        all_images = sorted([f for f in os.listdir(class_folder)
                             if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

        ## get test images##
        test_images = all_images[start_index:start_index + images_per_class]

        print(f"Found {len(test_images)} test images")

        ## test each image ##
        for i, img_name in enumerate(test_images, 1):
            img_path = os.path.join(class_folder, img_name)


            result = classifier.classify_image(img_path)

            if result['success']:
                prediction = result['top_prediction']
                confidence = result['confidence']


                results[class_name]['total'] += 1


                if prediction == class_name:
                    results[class_name]['correct'] += 1
                    status = "✓"
                else:
                    status = "✗"

                ## print progress every 25  ##
                if i % 25 == 0:
                    print(f"  Progress: {i}/{len(test_images)} images tested")
            else:
                print(f"  ERROR on {img_name}: {result['error']}")

    ## calculate and display final results ##
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    total_correct = 0
    total_images = 0

    ## show accuracy per class ##
    for class_name in classes:
        correct = results[class_name]['correct']
        total = results[class_name]['total']

        if total > 0:
            accuracy = (correct / total) * 100
        else:
            accuracy = 0

        print(f"{class_name:10} | {correct:3}/{total:3} correct | {accuracy:6.2f}% accuracy")

        total_correct += correct
        total_images += total

    ## calculate overall accuracy ##
    if total_images > 0:
        overall_accuracy = (total_correct / total_images) * 100
    else:
        overall_accuracy = 0

    print("=" * 70)
    print(f"OVERALL:     {total_correct:3}/{total_images:3} correct | {overall_accuracy:6.2f}% accuracy")
    print("=" * 70)

    return overall_accuracy


if __name__ == "__main__":

    ct_set_path = r"C:\Users\spdransf\Desktop\CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"

    print("\nStarting accuracy test...")
    print("This will test 100 images per class (400 total)")
    print("Using images NOT seen during training\n")

    overall_acc = test_accuracy(ct_set_path, images_per_class=100, start_index=500)

    print(f"\n✓ Testing complete!")
    print(f"✓ Use this number for your resume: {overall_acc:.2f}%")