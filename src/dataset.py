import json
from typing import Any
from pathlib import Path

from image_loader import load_images
import torch
from transformers import CLIPProcessor, CLIPModel
import sys
from memory_profiler import profile

dataset_list = [] # type: ignore
# use mps if on mac, cuda if on nvidia gpu, else cpu
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

def create_dataset(image_list: list[Any], train_mode: bool):
    global dataset_list
    dataset_list = [] # make it empty every time we call it again to create a new dadtaset

    # loop through all the images
    for image in image_list:
        # see if name contains fashion, anime, or silver
        # based on if it contains those create category: fashion, car, anime
        if "fashion" in image.filename:
            dataset_list.append(
                {
                    "category": "fashion",
                    "image_filename": image.filename,
                    "queries": [],
                    "label": []
                }
            )
        elif "silver" in image.filename:
            dataset_list.append(
                {
                    "category": "car",
                    "image_filename": image.filename,
                    "queries": [],
                    "label": []
                }
            )
        elif "anime" in image.filename:
            dataset_list.append(
                {
                    "category": "anime",
                    "image_filename": image.filename,
                    "queries": [],
                    "label": []
                }
            )

    if train_mode: # if we are in training mode
        # dump this dataset into the json file
        with open('data.json', 'w') as outfile:
            json.dump(dataset_list, outfile, indent=2)
    else: # we are in testing mode
        with open('test_sample.json', 'w') as outfile:
            json.dump(dataset_list, outfile, indent=2)

# @profile
@torch.no_grad()
def dataset(**kwargs):

    # create the dataset without any labels right now
    path = kwargs.get('path')
    if path != None:
        images_list = load_images(path=path)
    else:
        images_list = load_images()

    # TODO: rework this because i am making a new file for making test data
    # only if we're in train mode
    train_mode = kwargs.get('train') # kwargs variable that checks if we're in train or not. value of the variable is either true or false or none
    test_mode = kwargs.get('test') # kwargs variable that checks if we're in test or not. value of the variable is either true or false or none
    if train_mode: # if we are in train mode
        # i'm creating a variable so i can change it later if need me also just cleaner
        json_file = Path('data.json')
        json_created = True if json_file.is_file() else False

        # read json file
        if json_created: # if we already created the json file and we have update labels
            with open('data.json', 'r') as infile:
                data_list = json.load(infile)
        else: # if we haven't created the json file
            create_dataset(images_list, train_mode=True)
            print("please run this script again, dataset has been created")
            sys.exit()
    elif test_mode: # we are in testing mode
        json_file = Path('test_sample.json')
        json_created = True if json_file.is_file() else False

        if json_created: # we have the test.json file made
            with open('test.json', 'r') as infile:
                data_list = json.load(infile)
        else: # we have not created the file yet
            create_dataset(images_list, train_mode=False)
            print("run this script again, dataset has been created")
            sys.exit()

    # create a list that we are going to return
    return_list = []

    # create the model and processor so we can get the image and query embeddings to combine
    model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device) # type: ignore
    process = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')

    for image, item in zip(images_list, data_list): # type: ignore
        # if image.filename != item['image_filename']: 
        #     print(f"image: {image.filename}, data_item_filename: {item['image_filename']}")

        #  create the image embedding to use
        image_info = process(images=image, return_tensors='pt').to(device) # type: ignore
        image_features = model.get_image_features(pixel_values=image_info['pixel_values'])

        # item is a dict
        for query, label in zip(item['queries'], item['label']):
            text_info= process(text=query, return_tensors='pt', padding=True).to(device) # type: ignore
            text_features = model.get_text_features(input_ids=text_info['input_ids'], attention_mask=text_info['attention_mask'])

            # [1, 1024] tensor size
            concatenated_embedding = torch.cat((image_features.pooler_output, text_features.pooler_output), 1) #type: ignore

            # append to the list that we're going to return
            return_list.append(
                {
                    "image_filename": item['image_filename'],
                    "query": query,
                    "label": label,
                    "input": concatenated_embedding
                }
            )

    return return_list
def main():
    dataset(train=True, path='data/')


if __name__ == "__main__":
    # usage = resource.getrusage(resource.RUSAGE_SELF)
    # print(usage.ru_maxrss )
    main()
