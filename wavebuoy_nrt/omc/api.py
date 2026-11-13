import os
import requests
import base64

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

class omcApi:

    def __init__(self,
                 client_id=None,
                 client_secret=None
                 ):

        self.__client_id = client_id or os.getenv("ARDC_OMC_CLIENT_ID")
        self.__client_secret = client_secret or os.getenv("ARDC_OMC_CLIENT_SECRET")

        self.__api_access = self.get_access_token()
        self.__session = self.__api_access["session"]
        self.__access_token = self.__api_access["access_token"]

        self.pw_url = "https://api.omcinternational.com/portweather/"


    def get_access_token(self):
       
        token_url = "https://auth.omcinternational.com/oauth2/token"

        # get auth token
        authRequest = "grant_type=client_credentials"
        authClient = self.__client_id + ":" + self.__client_secret
        authHeader = "Basic " + base64.b64encode(authClient.encode("utf-8")).decode(
            "utf-8"
        )

        session = requests.session()
        session.trust_env = True
        res = session.post(
            token_url,
            data=authRequest,
            headers={
                "content-type": "application/x-www-form-urlencoded",
                "Authorization": authHeader,
            },
        )
        if res.status_code != 200:
            raise Exception(
                f"Error retrieving OMC API access token (status {res.status_code}): {res.text}"
            )

        authResponse = res.json()
        access_token = authResponse["access_token"]

        api_access = {"access_token": access_token, "session": session}

        return api_access

    def get_wave_data(self, wb_id, from_utc="-P1D"):

        url = self.pw_url + "v1/data/%s?from_utc=%s&to_utc=now&data_types=wave_observed" % (wb_id, from_utc)
        
        r = self.__session.get(
                url,
                headers={"Authorization": "Bearer " + self.__access_token, "User-Agent": "CentrePort"},
            )
     
        if r.status_code != 200:
            raise Exception("Error retrieving data from OMC API: %s" % r.text)
     
        response = r.json()
     
        if len(response) == 0:
            raise Exception("Response length == 0. No data found for wave buoy ID: %s" % wb_id)
        
        return self.normalise_json_data(response)
        
    def normalise_json_data(self, json_input_object):
        
        if json_input_object[0]['dimensions']['time'] == 0:
            # raise Exception("No data returned for source")
            return None
        
        df = pd.DataFrame()
        for i, var in enumerate(json_input_object[0]['variables'].keys()):
            df.insert(i, var, json_input_object[0]['variables'][var]["data"])

        # NOTE: 'time' is intentionally kept as a column; downstream processing reads raw_data['time']

        return df